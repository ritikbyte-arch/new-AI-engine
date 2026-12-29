# Training a small local model on our assistant

Goal: a 3B model (Llama 3.2) that is fast on the hospital's own computer and does what the big models do on this
assistant: pick the right tool, fill the fields, refuse correctly, answer in English, Hindi or Hinglish.

## Pipeline
1. `python -m training.generate`: Claude (the key saved on AI Admin, never printed or written) rewrites each seed
   (the golden eval cases, the help questions, the patient-report requests) in six typing styles, then answers it
   **through the real assistant** on a made-up hospital (`training/world.py`). A conversation is kept only if it passes
   `evals.run.check` (right tool, fields, no claimed save, patient reports only when approved, real reason given).
2. `python -m training.export`: writes `train.jsonl` (the exact text Ollama builds for llama3.2, plus the answer) and
   `heldout.json` (15% of the *questions*, with all their rewrites, never trained on).
3. `training/HIS_finetune_colab.ipynb`: QLoRA on a free T4, answers only, exports a GGUF.
4. `local-llm\Import-Model.ps1 ... -BaseModel llama3.2:3b`, then `python -m evals.run --provider saved --cases heldout.json`.
5. `python -m training.qa_pdf`: the question-and-answer PDF from the same conversations.

## Everyday flows (no Claude, no key, no cost)
`training/flows.py` holds the software's everyday requests in English, Hinglish and Hindi, with the right tool call
written next to each: vendor, manufacturer and rack records, purchase order, request and receiving, reports, screens the
assistant cannot work, refusals, and the faults in `corrections.json`. Each one is run through the real assistant on the
made-up hospital and kept only if it passes the eval checks.

1. `python -m training.build_flows --out .data/training/flows.jsonl --exclude <qa.json>` (about a minute).
   `--exclude` keeps your test questions out of training.
2. `python -m training.export --src .data/training/full.jsonl .data/training/orders.jsonl .data/training/patient.jsonl
   .data/training/flows.jsonl --out .data/training/dataset-v2`

For a new fault, add it to `corrections.json` and its correct calls to `_noted()` in `flows.py`.

## Item Master examples (`flows_item.py`, added 2026-12-22, not trained yet)
Adding an item from chat (`new_item`), opening its screen, refusing a user without the right, and the look-alike
requests that must NOT add one (stock, lists). English, Hinglish and Hindi, with typing mistakes; the scenarios are
in `flows.cases()` so every full rebuild includes them. To build only these (no key, no network, no GPU):

    uv run python -m training.build_flows --out .data/training/flows-item.jsonl --only flow-item-
    uv run python -m training.export --src .data/training/flows-item.jsonl --out .data/training/dataset-item

The v3 files are not touched. A real v4 run should rebuild ALL flows (the tool list and the "User lacks" line
the model reads changed when Item Master was added) and train once on that; `tests/test_training_item_flows.py`
checks every written call against the tool schema and runs each case through the real assistant.

## v5 (2026-12-26, built, not trained)
    # 1. every scenario through the real assistant, in 8 parts at once (about a minute); join the s*.jsonl files into flows-v5.jsonl
    python -m training.build_flows --shard 0/8 --exclude .data/training/exclude-v5.json --out s0.jsonl      # ... 7/8
    # 2. chat rows; golden questions are always kept out, --exclude adds the older test sets
    python -m training.export --src full.jsonl orders.jsonl patient.jsonl external-v5.jsonl flows-v5.jsonl --out dataset-v5-chat --exclude exclude-v5.json
    # 3. add the supplier-bill rows
    python -m training.invoice_text_rows --ocr invoice-vision/ocr-train.json --written 4000 --base dataset-v5-chat --out dataset-v5
    # 4. audit before paying for a GPU: exit code 1 means do not train
    python -m training.check_dataset --data dataset-v5 --exclude exclude-v5.json

After training, measure bill reading with `python -m evals.invoices.text_fields --local <address>` (v4.1: 46% of fields right on 8 bills of the
drawn test set; Claude Haiku 80%) and run v4.1 and v5 on the same day with the same eval: scores from before 2026-12-26 are not comparable.

### v5b (2026-12-28, built, not trained): the faults of the live test
`flows_v5_live.py` adds what v4.1 got wrong on the live test (and what it got right, so it is not lost): add, change, swap and remove on an open order or
request with the FULL list; another job while an order is open; the answer to "which item?" and "how many?"; the department of a request; totals
(`sum_field`) and "vendor wise" (`group_by`); no rows found; a vendor HIS does not have; "next" after two jobs; attempts to talk it out of its rules.
A case may name `rows` / `rows_absent`: the recorder rejects a chat whose table misses an item. `unclear` and `empty` make the made-up hospital ask back or find nothing.
Reports say "this month" / "last month" to the tool, never a calendar date: the first v5 build taught 2026-12-01 in 80 rows.
Same four commands as v5, with `flows-v5b.jsonl`, `dataset-v5b-chat` and `dataset-v5b`. `dataset-v5` is kept as it was; train v5b, not v5.
"not offered: [tool]" in the rejected file is a fault of the app (`app/orchestration/tool_scope.py`), not of the row: fix it there, no training can.

## Faults found in use
Add each wrong or inaccurate answer to `training/corrections.json`: the sentence (made-up data only), the expected
outcome (`tool`, `fields`, `component`), and `fault`, what went wrong. The next `generate` run rewrites and teaches them,
and `export` never holds them back.

## Patient approval
Patient reports (`admittedPatient`, `opdPatient`, `labTest`, `ipdBill`) are run twice: approved for the model that
answers, and not approved. Not approved must say so plainly: not "no permission", not "not in the software".

## Rules
Made-up data only (nothing from `HisWebApi`). No key goes to Colab. `.data/` is git-ignored: the dataset stays on this computer.
Optional vocabulary files: `training/vocab/README.md`.

## Trying the trained model from a Colab GPU (testing only)

The `.gguf` the notebook saves is in Google Drive (`his-finetune`). To let AI Admin use it from Colab:

1. Open the notebook, connect a T4, run `drive.mount("/content/drive")`, upload `training/colab_serve.py` to `/content`.
2. Run `exec(open("/content/colab_serve.py").read())`. It installs Ollama, builds `his-llama` the same way
   `local-llm/Import-Model.ps1` does (same 16K context), and opens a key-protected tunnel. It prints an address and a key.
   The gateway only passes `/v1/` calls that carry the key.
3. On this computer: `uv run python scripts/colab_bridge.py <address>`, then in AI Admin choose Local, address
   `http://localhost:11500/v1`, model `his-llama`, and the key.

Questions go to Google and Cloudflare: test data only. The free GPU quota runs out after a long training run;
if Colab says "Cannot connect to GPU backend", run the model on this computer instead (`local-llm\Start.ps1`).

## On a Jupyter server without a GPU (testing only)
Upload `training/colab_serve.py`, `training/his_ai_jupyter_cpu.ipynb` and the `.gguf` to the home folder, open the notebook, run cell 1 (what the
machine allows) and then cell 2. No administrator rights needed: programs and the key go to `~/.his-ai`, so the key survives a restart; the address does not.
It uses the processors the notebook is really given (cgroup limit), not all the computer reports, and sends empty lines while the model works because the
tunnel cuts a connection that is silent for 100 seconds. It prints the measured speed. The assistant gives up after 240 seconds (`local_timeout_seconds`).
The bridge step on this computer is the same as for Colab. Questions pass through that server and Cloudflare: test data only.

## Outside question sets
`python -m training.build_flows --out .data/training/flows-v3.jsonl --exclude <qa.json> --external <folder with train_core.jsonl and test.jsonl> --heldout-out .data/training/external-heldout.json`
uses only the questions (see `training/external.py`); the answers of such sets are never taught. Check a model on the held-out file with
`python -m evals.run --provider saved --pause 0 --cases .data/training/external-heldout.json`, then read the replies in `evals/results/saved-heldout.json`: the routing check does not catch an invented screen.

## Patram 1.5 on Kaggle (invoice pictures, made-up bills only)
`training/patram_serve.py` serves the model from a Kaggle notebook with "GPU T4 x2" and internet on; its first lines give the steps.
Every file is checked against the official checksums before the model's own code runs. Results and limits: `HIS_AI_Docs/39_V4_Training_Data_and_Bill_OCR.md`, section 11.

The chat model can run in the same notebook, so one session serves both (about 12 of 15 GB on the second GPU): add the `.gguf` dataset as input, save
`training/colab_serve.py` as `/tmp/chat_serve.py` with `while True: time.sleep(3600)` at the end, and start it as its own process with
`HIS_GATE_PORT=8001 CUDA_VISIBLE_DEVICES=1`. It uses the same `HIS_LOCAL_KEY`. Give each its own bridge port on the PC (for example 11501 and 11520).

## Trying another model on Kaggle
`training/colab_serve.py` can serve any model under the name AI Admin already asks for (`his-llama`):
`HIS_MODEL_BASE=qwen3.5:9b-q4_K_M` (a public model), `HIS_GGUF=v41` (one of our files) and `HIS_NO_THINKING=1` for
models that think before answering. The ready notebook is `.data/his_kaggle_models.ipynb`: change `MODEL`, restart, Run All.
Score a model on the PC: bridge it, save its address and key as the Local Model, then
`uv run python -m evals.run --provider saved --local http://localhost:11500/v1 --pause 0 --dump .data/<model>.json`.

## PaddleOCR-VL 1.8 invoice reader on Colab (made-up bills only)
`.data/his_colab_invoice_reader.ipynb` (T4, Run all): `training/paddle_reader.py` copies the text with PaddleOCR-VL 1.8,
a small Ollama model sorts it into fields, and it answers like the Patram server. On the PC:
`HIS_BRIDGE_PORT=11520 python scripts/colab_bridge.py <ADDRESS>`; in AI Admin save "Invoice Picture Reader", model
`paddle-reader`, address `http://localhost:11520/v1`, and tick Invoice Reading. Ran on a Colab T4 on 2026-12-28 (63% of values right on 20 made-up bills).
The notebook's last cell also serves v4.1 chat from the same T4: put `his-llama-v41.gguf` in Google Drive; bridge it on 11500.
