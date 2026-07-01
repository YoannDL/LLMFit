$ErrorActionPreference = "Stop"

python -m pip install -e ".[dev]"

Write-Host ""
Write-Host "LLMFit development install is ready."
Write-Host "Next: llmfit doctor"
