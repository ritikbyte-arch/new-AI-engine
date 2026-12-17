# Every automated check of the assistant, in one command. Stops at the first failure.
# Needs no API key and costs nothing: the accuracy run (evals) is separate.
$ErrorActionPreference = 'Stop'
$ai = Split-Path $PSScriptRoot -Parent
$root = Split-Path $ai -Parent
$env:DOTNET_ROLL_FORWARD = 'Major'

function Invoke-Step([string]$Name, [string]$Folder, [scriptblock]$Run) {
    Write-Host "== $Name"
    Set-Location (Join-Path $root $Folder)
    & $Run
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $Name"; exit 1 }
}

$out = Join-Path $ai '.data\aichecks'
$start = Get-Location
try {
    Invoke-Step 'AI server tests' 'his-ai' { uv run pytest -q }
    Invoke-Step 'AI server lint' 'his-ai' { uv run ruff check app tests evals scripts }
    Invoke-Step 'AI server types' 'his-ai' { uv run mypy }
    Invoke-Step 'HIS build of the assistant' 'HisWebApi.AiChecks' { dotnet build --nologo -v q -o $out }
    Invoke-Step 'HIS rule checks' 'HisWebApi.AiChecks' { dotnet (Join-Path $out 'HisWebApi.AiChecks.dll') }
    Invoke-Step 'Frontend assistant tests' 'HIS_Frontend' { npx vitest run src/components/hisAssistant }
    Write-Host 'All checks passed.'
}
finally { Set-Location $start }
