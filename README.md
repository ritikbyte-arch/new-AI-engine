# his-ai

AI server of the HIS assistant (Python, FastAPI, Pydantic AI). Only the HIS API (`HisWebApi`) calls it; the
browser never does. `HisWebApi` and `HIS_Frontend` are separate projects and are not in this repository.

## Run it
Needs [uv](https://docs.astral.sh/uv/) (it fetches Python 3.12 itself). Windows PowerShell, from this folder:

```powershell
uv sync
```
```powershell
uv run python scripts/dev_keys.py
```
```powershell
uv run uvicorn app.main:app --host 127.0.0.1 --port 8100
```
Check it: `Invoke-RestMethod http://127.0.0.1:8100/health`

`dev_keys.py` makes a development signing key pair once: the public key in `.secrets/`, the private key for HIS
in `~/.his-ai/`. Redis is optional (`HISAI_REDIS_URL`); without it, chat state is kept in memory.
All settings are listed in `.env.example`.

## Test without an AI model (free)
```powershell
uv run pytest
```

## Test with Claude (uses your key, costs money)
```powershell
$env:HISAI_ANTHROPIC_API_KEY = "<your key>"
```
```powershell
$env:HISAI_ANTHROPIC_STRONG_MODEL = "claude-haiku-5-5"
```
```powershell
uv run python -m evals.run --provider anthropic --pause 1 --only "c1,i1"
```
Leave out `--only` to run every case. The cases use a fake HIS with made-up data; no HIS is needed. Results are
written to `evals/results/`. Never put a key in a file that Git tracks.

## With the whole application
Put this folder next to `HisWebApi` and `HIS_Frontend`, start SQL Server and Redis, then in three terminals:

```powershell
.\scripts\Start-Dev.ps1 ai
```
```powershell
.\scripts\Start-Dev.ps1 his
```
```powershell
.\scripts\Start-Dev.ps1 web
```
Open http://localhost:3000/GWSNHIS and press **HIS AI**. The model and its key are set on the **AI Admin** tab
(Claude, GPT, Groq, Gemini, or a local OpenAI-compatible server such as Ollama); keys are stored encrypted.

## Deploy
Set `AiAssistant` in HisWebApi (`Enabled`, `BaseUrl`, `PrivateKeyPath`, client certificate) and copy only the
public key to the AI server (`.secrets/delegation_public.pem`). Certificates: `scripts/dev_certs.py`.
Kill switch: `AiAssistant:Enabled=false` in HIS or `HISAI_ENABLED=false` here.

## Monitoring (OpenTelemetry)
Set `HISAI_OTEL_ENDPOINT` to an OTLP/HTTP collector (e.g. `http://127.0.0.1:4318`); empty sends nothing.
Each turn sends one `assistant.turn` span and the metrics `assistant.turns`, `assistant.turn.duration` (ms) and
`assistant.tokens`: scope, provider, screen name, tool names, hospital id, correlation id (matches the audit row),
token counts and the class of an error. No message text, replies or user ids.
