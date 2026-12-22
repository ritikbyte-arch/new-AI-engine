"""Fine-tunes the small model on an NVIDIA GPU, the same way here and on Modal (training/modal_train.py).

On your own Linux or WSL2 computer (see docs/LOCAL_LLM_SETUP.md):

    python finetune.py --data train.jsonl --out out/v2 --llama-cpp ~/llama.cpp --max-steps 30   (short check)
    python finetune.py --data train.jsonl --out out/v2full --llama-cpp ~/llama.cpp              (full run)

Writes <out>/his-llama.gguf, the adapter and result.json. It starts from the base model and the whole dataset,
not from a quantised .gguf, which would lose quality. A stopped full run continues from its last checkpoint.
Made-up training data only.
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

BASE_MODEL = "unsloth/Llama-3.2-3B-Instruct"
MAX_LEN = 8192  # longest prompt+answer kept
LORA_RANK = 32


def calls_in(text: str) -> list[tuple[str, Any]]:
    """The {"name": ..., "parameters": ...} calls in an answer; none means plain text."""
    found: list[tuple[str, Any]] = []
    decoder, position = json.JSONDecoder(), 0
    while (start := text.find('{"name"', position)) >= 0:
        try:
            value, end = decoder.raw_decode(text[start:])
        except ValueError:
            return [*found, ("BROKEN", text[start:])]
        found.append((value.get("name"), value.get("parameters")))
        position = start + end
    return found


def fine_tune(data: Path, out: Path, llama: Path, work: Path, epochs: int = 2, max_steps: int = 0,
              saved: Callable[[], None] = lambda: None, batch: int = 1) -> dict[str, Any]:
    """saved() is called after each checkpoint and at the end (Modal commits its volume there).

    batch: examples per step on the GPU; accumulation keeps 8 examples per update whatever the batch."""
    from unsloth import FastLanguageModel, is_bfloat16_supported  # noqa: I001  first: it patches transformers

    import torch
    from datasets import Dataset
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments

    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines() if line]

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL, max_seq_length=MAX_LEN, dtype=None, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model, r=LORA_RANK, lora_alpha=LORA_RANK, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=3407)

    bos = tokenizer.bos_token_id

    def encode(row: dict[str, Any]) -> dict[str, list[int]]:
        prompt = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
        answer = tokenizer(row["completion"], add_special_tokens=False)["input_ids"]
        ids = [bos] + prompt + answer
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * (1 + len(prompt)) + answer}

    # the answer must end with the real end-of-turn token, or the model never learns to stop
    assert tokenizer.convert_tokens_to_ids("<|eot_id|>") in encode(rows[0])["input_ids"][-2:], "end token not recognised"
    seeds = sorted({r["seed"] for r in rows})
    random.Random(1).shuffle(seeds)
    check_seeds = set(seeds[: max(8, len(seeds) // 20)])
    keep = [(r, e) for r, e in ((r, encode(r)) for r in rows) if len(e["input_ids"]) <= MAX_LEN]
    train_ds = Dataset.from_list([e for r, e in keep if r["seed"] not in check_seeds])
    check_rows = [r for r, _ in keep if r["seed"] in check_seeds]
    check_ds = Dataset.from_list([e for r, e in keep if r["seed"] in check_seeds])
    print(f"{len(train_ds)} to train on, {len(check_ds)} to check on, {len(rows) - len(keep)} too long", flush=True)

    class Keep(TrainerCallback):
        def on_save(self, *args: Any, **kwargs: Any) -> None:
            saved()

    settings = TrainingArguments(
        output_dir=str(out / "checkpoints"), per_device_train_batch_size=batch, gradient_accumulation_steps=8 // batch,
        num_train_epochs=epochs, max_steps=max_steps or -1, learning_rate=2e-4, lr_scheduler_type="cosine",
        warmup_steps=10, weight_decay=0.01, optim="adamw_8bit", fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(), logging_steps=10, eval_strategy="steps", eval_steps=100,
        per_device_eval_batch_size=1, save_strategy="steps", save_steps=100, save_total_limit=2,
        report_to="none", seed=3407)
    trainer = Trainer(model=model, args=settings, train_dataset=train_ds, eval_dataset=check_ds, callbacks=[Keep()],
                      data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100))
    resume = not max_steps and any((out / "checkpoints").glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=resume or None)

    FastLanguageModel.for_inference(model)
    stop = [tokenizer.convert_tokens_to_ids("<|eot_id|>"), tokenizer.eos_token_id]
    result: dict[str, Any] = {"examples": len(train_ds), "steps": trainer.state.global_step, "toolAnswers": 0,
                              "rightTool": 0, "sameArguments": 0, "textAnswers": 0, "textWithToolCall": 0}
    for row in random.Random(2).sample(check_rows, min(100, len(check_rows))):
        ids = tokenizer(row["prompt"], add_special_tokens=False, return_tensors="pt")["input_ids"]
        ids = torch.cat([torch.tensor([[bos]]), ids], dim=1).to("cuda")
        made = model.generate(input_ids=ids, max_new_tokens=300, do_sample=False, eos_token_id=stop)
        got = calls_in(tokenizer.decode(made[0][ids.shape[1]:], skip_special_tokens=True))
        want = calls_in(row["completion"])
        if want:
            result["toolAnswers"] += 1
            if [n for n, _ in got] == [n for n, _ in want]:
                result["rightTool"] += 1
                result["sameArguments"] += [a for _, a in got] == [a for _, a in want]
        else:
            result["textAnswers"] += 1
            result["textWithToolCall"] += bool(got)

    model.save_pretrained(str(out / "adapter"))  # enough to continue training later
    tokenizer.save_pretrained(str(out / "adapter"))
    # merged and converted in a scratch folder: only the small quantised file stays in the output
    merged, full = str(work / "merged"), str(work / "f16.gguf")
    model.save_pretrained_merged(merged, tokenizer, save_method="merged_16bit")
    subprocess.run([sys.executable, str(llama / "convert_hf_to_gguf.py"), merged, "--outtype", "f16", "--outfile", full],
                   check=True, env={**os.environ, "PYTHONPATH": str(llama / "gguf-py")})
    subprocess.run([str(llama / "build" / "bin" / "llama-quantize"), full, str(out / "his-llama.gguf"), "Q4_K_M"], check=True)
    shutil.rmtree(merged)
    os.remove(full)
    result["ggufGB"] = round((out / "his-llama.gguf").stat().st_size / 1e9, 2)
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    saved()
    print(json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="train.jsonl from training.export")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--llama-cpp", type=Path, required=True, help="a built llama.cpp folder")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=0, help="stop early to check the whole path (0 = full run)")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.out.parent if args.out.parent.exists() else None) as work:
        fine_tune(args.data, args.out, args.llama_cpp.expanduser(), Path(work), args.epochs, args.max_steps)


if __name__ == "__main__":
    main()
