# Builds the AI server as a program that needs no Python on the server:  dist\his-ai\his-ai.exe
#   .\scripts\Build-Exe.ps1                 result: C:\his-ai-build\dist\his-ai
#   .\scripts\Build-Exe.ps1 -Target D:\somewhere
# It builds outside the project folder on purpose: OneDrive locks thousands of freshly written files.
# Build on a Windows computer with uv installed; copy the whole dist\his-ai folder to the server.
param([string]$Target = 'C:\his-ai-build')
$ErrorActionPreference = 'Stop'
$ai = Split-Path $PSScriptRoot -Parent
Set-Location $ai

uv sync
uv run pyinstaller --noconfirm --onedir --name his-ai `
    --distpath (Join-Path $Target 'dist') --workpath (Join-Path $Target 'work') --specpath $Target `
    --paths $ai `
    --collect-submodules app `
    --collect-submodules pydantic_ai `
    --collect-submodules uvicorn `
    --collect-submodules opentelemetry `
    --collect-all anthropic `
    --collect-all openai `
    --collect-all google.genai `
    --copy-metadata genai-prices `
    --copy-metadata pydantic-ai-slim `
    --copy-metadata pydantic-graph `
    --copy-metadata anthropic `
    --copy-metadata openai `
    --copy-metadata google-genai `
    --hidden-import aiosqlite `
    scripts/serve_exe.py
if ($LASTEXITCODE -ne 0) { throw 'The build failed.' }

# knowledge and registry are plain files the server reads at run time: they sit beside the .exe where they can be updated
$built = Join-Path $Target 'dist\his-ai'
foreach ($folder in 'knowledge', 'registry') {
    Remove-Item (Join-Path $built $folder) -Recurse -Force -ErrorAction SilentlyContinue
    Copy-Item (Join-Path $ai $folder) (Join-Path $built $folder) -Recurse
}
Write-Host "Done: $built\his-ai.exe  (copy the whole folder to the server)"
