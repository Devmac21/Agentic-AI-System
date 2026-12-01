# Point the app at Groq. You paste the key at the prompt; it is saved only in .env.
param(
    [string]$EnvPath = (Join-Path $PSScriptRoot "..\.env"),
    [switch]$SkipCheck
)
$ErrorActionPreference = "Stop"
$base = "https://api.groq.com/openai/v1"

$secure = Read-Host "Paste your Groq API key (it stays hidden), then press Enter" -AsSecureString
$key = (New-Object System.Net.NetworkCredential("", $secure)).Password.Trim()
if (-not $key.StartsWith("gsk_")) { Write-Host "That does not look like a Groq key (gsk_...). Nothing changed."; exit 1 }

$model = "llama-3.3-70b-versatile"
if (-not $SkipCheck) {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    try {
        $ids = (Invoke-RestMethod "$base/models" -Headers @{ Authorization = "Bearer $key" }).data.id
    } catch {
        Write-Host "Groq did not accept the key or could not be reached. Nothing changed. $($_.Exception.Message)"
        exit 1
    }
    $wanted = @($model, "openai/gpt-oss-20b", "llama-3.1-8b-instant", "allam-2-7b")
    $model = $wanted | Where-Object { $ids -contains $_ } | Select-Object -First 1
    if (-not $model) { Write-Host "None of the expected models are available. Yours: $($ids -join ', ')"; exit 1 }
}

$new = [ordered]@{ OPENAI_API_KEY = $key; OPENAI_BASE_URL = $base; CHAT_MODEL = $model }
$lines = @(Get-Content $EnvPath -Encoding UTF8 | Where-Object { $_ -notmatch "^\s*(OPENAI_API_KEY|OPENAI_BASE_URL|CHAT_MODEL)\s*=" })
$lines += $new.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }
# No byte-order mark, so the app reads the first line correctly.
[IO.File]::WriteAllLines((Resolve-Path $EnvPath).Path, [string[]]$lines)
Write-Host "Saved. The app will use Groq with model $model. Close and restart the app."
