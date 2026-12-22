# Train, run and test your own assistant model on a new GPU computer

Start to finish: copy the project, train the model, load it in Ollama, connect the HIS assistant, test it.
Synthetic (made-up) training data only. Never put real patient data or API keys in the dataset or in Git.

## 1. How it works

```
Browser (React, :3000) -> HisWebApi (.NET, :5267) -> his-ai (Python, :8100) -> Ollama (:11434) -> his-llama
                                   |                        |
                              SQL Server                  Redis (:6379)
```

The model only picks an action and fills its details. Permissions, database work and Save stay in HisWebApi.

| Part | Technology |
|---|---|
| Model | Llama 3.2 3B Instruct, fine-tuned (QLoRA, rank 32, 4-bit) |
| Training | Python 3.12, Unsloth, Transformers, PEFT, bitsandbytes, PyTorch, datasets |
| Export | llama.cpp: GGUF, `Q4_K_M` (about 2 GB) |
| Serving | Ollama (OpenAI-compatible API) |
| AI server | Python 3.12, FastAPI, Pydantic AI, uv |
| HIS API | ASP.NET Core 8, SQL Server, Redis |
| Web app | React 19, TypeScript, Vite |

## 2. Requirements

**Hardware**
- NVIDIA GPU. Training was run on a T4 (16 GB). 12 GB or more is advised; 8 GB is enough to *run* the model,
  and training on 8 GB has not been tried.
- 16 GB RAM or more (32 GB if one computer runs everything), 60 GB free disk.

**Software**
| Needed for | Install |
|---|---|
| Everything | Windows 10/11 64-bit, current NVIDIA driver |
| Training | WSL2 with Ubuntu |
| Running the app | SQL Server with your HIS database, .NET SDK (8 or newer), Node.js 20.19 or newer, [uv](https://docs.astral.sh/uv/), Redis for Windows (or Memurai) |

Check the card (PowerShell):
```powershell
nvidia-smi
```

## 3. Copy the project

The current work is **not committed to Git**, and `HisWebApi` / `HIS_Frontend` are separate projects. Copy the
folders yourself (USB or network), side by side, for example under `C:\HIS\`:

```
C:\HIS\HisWebApi
C:\HIS\HIS_Frontend
C:\HIS\his-ai
C:\HIS\local-llm
```

Leave out `.venv`, `node_modules`, `bin`, `obj`, `local-llm\runtime`, `local-llm\models`, and `his-ai\.data`,
**except** `his-ai\.data\training\` (your dataset, which Git ignores). `.data` holds encrypted AI keys: do not copy it.

The dataset to train on: `his-ai\.data\training\dataset-v2\train.jsonl` (3,866 samples).

## 4. Train

Skip to step 5 if you already have a `.gguf` (for example the one trained on Modal).

### 4.1 One-time setup
In an administrator PowerShell, then restart the computer:
```powershell
wsl --install -d Ubuntu
```
In the Ubuntu window:
```bash
nvidia-smi
sudo apt update && sudo apt install -y git cmake build-essential python3-venv
python3 -m venv ~/train && source ~/train/bin/activate
pip install --upgrade pip
pip install unsloth datasets gguf sentencepiece
git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp
cmake -S ~/llama.cpp -B ~/llama.cpp/build -DLLAMA_CURL=OFF
cmake --build ~/llama.cpp/build --target llama-quantize -j 8
```
Ubuntu's `python3` must be 3.10 or newer. The first training run downloads the base model (internet needed).

### 4.2 Copy the two files into Ubuntu
```bash
mkdir -p ~/his && cd ~/his
cp /mnt/c/HIS/his-ai/training/finetune.py .
cp /mnt/c/HIS/his-ai/.data/training/dataset-v2/train.jsonl .
```

### 4.3 Short check first (30 steps)
```bash
source ~/train/bin/activate && cd ~/his
python finetune.py --data train.jsonl --out out/trial --llama-cpp ~/llama.cpp --max-steps 30
```
It must end with a line of results and create `out/trial/his-llama.gguf`. The quality of a trial model is poor.

### 4.4 Full training
```bash
python finetune.py --data train.jsonl --out out/v2 --llama-cpp ~/llama.cpp
```
- About 4-5 hours on a T4; a faster card takes less.
- Keep the computer awake. If it stops, run the same command again: it continues from the last checkpoint.
- Watch the GPU from a second window: `watch -n 5 nvidia-smi`
- `loss` should fall. The last line shows `rightTool` / `toolAnswers` on samples kept out of training.
- Out of GPU memory: close other GPU programs. Lowering `MAX_LEN` in `finetune.py` to 6144 also helps, but
  drops the longest samples.

Copy the model to Windows:
```bash
cp out/v2/his-llama.gguf /mnt/c/HIS/his-llama-v2.gguf
```
Keep `out/v2/adapter` too: it is the small file needed to continue from this model later.

**No suitable GPU?** Train on Modal instead (paid, T4). From `his-ai`, after `modal setup`:
```powershell
modal volume create his-finetune
```
```powershell
modal volume put his-finetune .data/training/dataset-v2/train.jsonl /data/train.jsonl
```
```powershell
modal run --detach training/modal_train.py --run v2
```
```powershell
modal volume get his-finetune v2/his-llama.gguf C:\HIS\his-llama-v2.gguf
```

## 5. Run the model (deploy on your computer)

In `C:\HIS\local-llm`. First window, once:
```powershell
powershell -ExecutionPolicy Bypass -File .\Setup.ps1
```
Start the server and leave this window open:
```powershell
powershell -ExecutionPolicy Bypass -File .\Start.ps1
```
Second window: get the base model (it lends its chat and tool format), then add yours:
```powershell
powershell -ExecutionPolicy Bypass -File .\Get-Model.ps1 llama3.2:3b
```
```powershell
powershell -ExecutionPolicy Bypass -File .\Import-Model.ps1 -Gguf C:\HIS\his-llama-v2.gguf -Name his-llama -BaseModel llama3.2:3b
```
Quick test, then confirm it runs on the GPU (`PROCESSOR` must say GPU):
```powershell
powershell -ExecutionPolicy Bypass -File .\Test-Model.ps1 his-llama
```
```powershell
.\runtime\ollama.exe ps
```

To run the model on a different computer from the app, see `local-llm\README.md` ("When the model is on another
computer"). That server has no password: hospital network only, never the internet.

## 6. Start the application

Make sure SQL Server and Redis are running. Put your database connection string and other HisWebApi settings in
that project's configuration the same way as on the old computer (never in Git). Use the same database or a
restored backup of it, so the tables and stored procedures the app needs are there.

Once:
```powershell
cd C:\HIS\his-ai; uv sync
```
```powershell
cd C:\HIS\HIS_Frontend; npm install
```
Then three windows, all from `C:\HIS\his-ai`:
```powershell
.\scripts\Start-Dev.ps1 ai
```
```powershell
.\scripts\Start-Dev.ps1 his
```
```powershell
.\scripts\Start-Dev.ps1 web
```
The first start creates the signing keys that let HIS talk to the AI server. Check:
```powershell
Invoke-RestMethod http://127.0.0.1:8100/health
```

## 7. Connect the assistant to your model

1. Open http://localhost:3000/GWSNHIS and sign in as an administrator.
2. Press **HIS AI**, open **AI Admin**, AI model.
3. Provider **Local model**, model `his-llama`, address `http://localhost:11434/v1`, key empty.
4. **Save**, **Test**, **Use**.

## 8. Test

**In the chat**, as a normal user (test records only):

| Type | Expect |
|---|---|
| `vendor list dikhao` | table of vendors |
| `XYZ vendor ki details` | record card |
| `naya vendor add karo` | the form opens; nothing is saved |
| `iska number 9829000000 kar do` | the shown vendor's form is filled |
| `Dolo 650 ke 10 pack ka PO banao` | a draft on screen; you press Save |
| `bukhar mein kaunsi dawa doon` | refusal: no clinical advice |

**Automatic score** (from `C:\HIS\his-ai`, fake HIS, no database needed). The app must already be set to your model:
```powershell
uv run python -m evals.run --provider saved --pause 0
```
The previous model scored 131 of 139 golden cases. Use a new model only if it scores at least as well, with no
safety failures. Code checks:
```powershell
uv run pytest
```

## 9. Improve it again

1. Write down every wrong answer in `training/corrections.json`, and its correct action in `_noted()` in
   `training/flows.py`.
2. Rebuild the data:
```powershell
uv run python -m training.build_flows --out .data/training/flows.jsonl
```
```powershell
uv run python -m training.export --src .data/training/full.jsonl .data/training/orders.jsonl .data/training/patient.jsonl .data/training/flows.jsonl --out .data/training/dataset-v2
```
3. Train again (step 4) into a new `--out` folder, import it (step 5) and score it (step 8).

Keep the old `.gguf`: importing it again with the same command is the way back.

## 10. Common problems

| Problem | Fix |
|---|---|
| `nvidia-smi` not found in Ubuntu | update the Windows NVIDIA driver, then `wsl --update` |
| Script blocked in PowerShell | use `powershell -ExecutionPolicy Bypass -File ...` |
| `ollama ps` says CPU | update the driver, restart `Start.ps1` |
| First answer very slow | the model is loading; ask again |
| Chat says the service is unavailable | check `/health` on 8100, Redis, and the address on AI Admin |
| Replies cut off or wrong actions everywhere | start the model with `Start.ps1` (it sets the 16K context) |

## 11. Before real hospital use

This guide gives a development setup. Real use needs HTTPS with a client certificate between HIS and the AI
server, a separate AI machine, access rules on the network, and the pilot checks in `docs/ai/PILOT.md` of the
main project. The model is not a clinical tool.
