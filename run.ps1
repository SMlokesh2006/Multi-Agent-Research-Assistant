<#
.SYNOPSIS
Windows PowerShell task runner (equivalent to Makefile targets).

.EXAMPLE
.\run.ps1 install
.\run.ps1 dev
.\run.ps1 cli "What are the latest advances in quantum computing?"
.\run.ps1 test
.\run.ps1 lint
.\run.ps1 eval
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("install", "dev", "cli", "eval", "test", "lint", "help")]
    [string]$Task = "help",

    [Parameter(Position = 1, ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    if ($Task -eq "install") {
        Write-Host "Creating virtual environment in .venv..."
        python -m venv (Join-Path $ProjectRoot ".venv")
    } else {
        Write-Warning ".venv not found. Falling back to system python (run '.\run.ps1 install' first)."
        $VenvPython = "python"
    }
}

switch ($Task) {
    "install" {
        & $VenvPython -m pip install -e ".[dev]"
        exit $LASTEXITCODE
    }
    "dev" {
        & $VenvPython -m uvicorn src.server:app --reload --host 127.0.0.1 --port 8000 @ExtraArgs
        exit $LASTEXITCODE
    }
    "cli" {
        & $VenvPython -m src.cli @ExtraArgs
        exit $LASTEXITCODE
    }
    "eval" {
        & $VenvPython -m src.evaluation @ExtraArgs
        exit $LASTEXITCODE
    }
    "test" {
        & $VenvPython -m pytest tests/ -v @ExtraArgs
        exit $LASTEXITCODE
    }
    "lint" {
        & $VenvPython -m ruff check src/ tests/
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $VenvPython -m ruff format --check src/ tests/
        exit $LASTEXITCODE
    }
    default {
        Write-Host "Available tasks:"
        Write-Host "  .\run.ps1 install       Create .venv (if needed) and install dependencies"
        Write-Host "  .\run.ps1 dev           Start FastAPI server at http://127.0.0.1:8000"
        Write-Host "  .\run.ps1 cli [query]   Run interactive CLI"
        Write-Host "  .\run.ps1 eval          Run LangSmith evaluation suite"
        Write-Host "  .\run.ps1 test          Run pytest suite"
        Write-Host "  .\run.ps1 lint          Run ruff lint and format checks"
    }
}
