# Starts one part of the development stack. Run each in its own terminal:
#   .\scripts\Start-Dev.ps1 ai | his | web
# Ports (8100, 5267, 3000) do not collide with an already running HisWebApi (5257) or Vite (5173).
param([Parameter(Mandatory)][ValidateSet('ai', 'his', 'web')] [string]$Part)

$ai = Split-Path $PSScriptRoot -Parent
$root = Split-Path $ai -Parent

switch ($Part) {
    'ai' {
        Set-Location $ai
        uv run python scripts/dev_keys.py
        $env:HISAI_HIS_BASE_URL = 'http://127.0.0.1:5267/api/internal/ai/v1/'
        $env:HISAI_REDIS_URL = 'redis://127.0.0.1:6379/5'
        $env:HISAI_PROVIDER_KEYS_FILE = Join-Path $root 'his_agentic_ai\.env'
        uv run uvicorn app.main:app --host 127.0.0.1 --port 8100
    }
    'his' {
        Set-Location (Join-Path $root 'HisWebApi')
        $out = Join-Path $ai '.data\hisapi'
        $env:DOTNET_ROLL_FORWARD = 'Major'
        dotnet build HISWEBAPI.csproj -o $out --nologo -v q
        $env:ASPNETCORE_ENVIRONMENT = 'Development'
        $env:ASPNETCORE_URLS = 'http://localhost:5267'
        # kept in Redis, so admin switches and approvals survive a restart, as in production
        $env:Redis__Configuration = '127.0.0.1:6379'
        $env:AiAssistant__Enabled = 'true'
        $env:AiAssistant__BaseUrl = 'http://127.0.0.1:8100/'
        $env:AiAssistant__PrivateKeyPath = Join-Path $HOME '.his-ai\delegation_private.pem'
        $env:AllowedOrigins__0 = 'http://localhost:3000'
        dotnet (Join-Path $out 'HISWEBAPI.dll') --contentRoot (Get-Location).Path
    }
    'web' {
        Set-Location (Join-Path $root 'HIS_Frontend')
        $env:VITE_API_BASE_URL = 'http://localhost:5267/api'
        $env:VITE_HIS_ASSISTANT = '1'
        npx vite --port 3000 --strictPort --open false
    }
}
