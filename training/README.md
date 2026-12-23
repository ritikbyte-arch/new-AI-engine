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

## Outside question sets
`python -m training.build_flows --out .data/training/flows-v3.jsonl --exclude <qa.json> --external <folder with train_core.jsonl and test.jsonl> --heldout-out .data/training/external-heldout.json`
uses only the questions (see `training/external.py`); the answers of such sets are never taught. Check a model on the held-out file with
`python -m evals.run --provider saved --pause 0 --cases .data/training/external-heldout.json`, then read the replies in `evals/results/saved-heldout.json`: the routing check does not catch an invented screen.
