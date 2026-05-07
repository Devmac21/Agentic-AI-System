# Push this project to https://github.com/Devmac21/Agentic-AI-System
# Run from repo root:  powershell -ExecutionPolicy Bypass -File scripts/push-to-github.ps1

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Root

Write-Host "Repo root: $Root"

if (-not (Test-Path ".git")) {
    git init
}

# Remote (replace if you already use SSH)
$remoteUrl = "https://github.com/Devmac21/Agentic-AI-System.git"
$hasOrigin = git remote get-url origin 2>$null
if ($LASTEXITCODE -ne 0) {
    git remote add origin $remoteUrl
} else {
    git remote set-url origin $remoteUrl
}

git add -A
$status = git status --porcelain
if ($status) {
    git commit -m "Initial commit: research copilot, retrieval, Streamlit, eval UI"
} else {
    Write-Host "Nothing to commit (working tree clean)."
}

git branch -M main
git push -u origin main

Write-Host "Done. If push failed, sign in: gh auth login   or use a Personal Access Token when prompted."
