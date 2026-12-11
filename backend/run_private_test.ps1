$ErrorActionPreference = "Stop"

# Check presence only. Never echo, persist, or add the credential to process arguments.
if ([string]::IsNullOrWhiteSpace($env:GEMINI_API_KEY)) {
    Write-Error "GEMINI_API_KEY is missing from this PowerShell session. Set it here first: `$env:GEMINI_API_KEY = '<throwaway-key>'"
    exit 1
}

$backendDir = $PSScriptRoot
$sourceDb = Join-Path $backendDir "pedagogyiq.db"
if (-not (Test-Path -LiteralPath $sourceDb -PathType Leaf)) {
    Write-Error "The source database was not found at $sourceDb"
    exit 1
}

$tempRoot = [System.IO.Path]::GetFullPath([System.IO.Path]::GetTempPath())
$testRoot = [System.IO.Path]::GetFullPath((Join-Path $tempRoot ("pedagogyiq-private-" + [guid]::NewGuid().ToString("N"))))
if (-not $testRoot.StartsWith($tempRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    Write-Error "Refusing to create a test database outside the system temporary directory."
    exit 1
}
New-Item -ItemType Directory -Path $testRoot | Out-Null
$testDb = Join-Path $testRoot "pedagogyiq-private.db"

$pythonExe = Join-Path $backendDir ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $pythonExe -PathType Leaf)) { $pythonExe = "python" }

$oldEnvironment = @{}
$environmentOverrides = @{
    PEDAGOGYIQ_DB_PATH = $testDb
    LLM_PROVIDER_QUIZ = "gemini"
    LLM_PROVIDER_CODING = "gemini"
    LLM_DRY_RUN = "0"
}
foreach ($name in @("LLM_MODEL_QUIZ", "LLM_MODEL_CODING")) {
    $current = [Environment]::GetEnvironmentVariable($name, "Process")
    if ([string]::IsNullOrWhiteSpace($current) -or -not $current.StartsWith("gemini-")) {
        $environmentOverrides[$name] = "gemini-3.5-flash"
    }
}
foreach ($name in $environmentOverrides.Keys) {
    $oldEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, "Process")
    [Environment]::SetEnvironmentVariable($name, $environmentOverrides[$name], "Process")
}

try {
    # SQLite's backup API makes a consistent copy even when the main DB is open.
    $env:PEDAGOGYIQ_PRIVATE_SOURCE_DB = $sourceDb
    $env:PEDAGOGYIQ_PRIVATE_COPY_DB = $testDb
    $backupCode = "import os, sqlite3; s=sqlite3.connect(os.environ['PEDAGOGYIQ_PRIVATE_SOURCE_DB']); d=sqlite3.connect(os.environ['PEDAGOGYIQ_PRIVATE_COPY_DB']); s.backup(d); d.close(); s.close()"
    & $pythonExe -c $backupCode
    if ($LASTEXITCODE -ne 0) { throw "Could not create the temporary SQLite backup." }
    Remove-Item Env:PEDAGOGYIQ_PRIVATE_SOURCE_DB, Env:PEDAGOGYIQ_PRIVATE_COPY_DB -ErrorAction SilentlyContinue

    Write-Host "Private API: http://127.0.0.1:8000"
    Write-Host "Using a disposable database copy. Stop with Ctrl+C; the copy is removed on exit."
    Push-Location $backendDir
    try {
        & $pythonExe -m uvicorn main:app --host 127.0.0.1 --port 8000
        if ($LASTEXITCODE -ne 0) { throw "The private test backend stopped with an error." }
    }
    finally { Pop-Location }
}
finally {
    Remove-Item Env:PEDAGOGYIQ_PRIVATE_SOURCE_DB, Env:PEDAGOGYIQ_PRIVATE_COPY_DB -ErrorAction SilentlyContinue
    foreach ($name in $oldEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $oldEnvironment[$name], "Process")
    }
    $resolvedRoot = [System.IO.Path]::GetFullPath($testRoot)
    if ($resolvedRoot.StartsWith($tempRoot, [System.StringComparison]::OrdinalIgnoreCase) -and (Test-Path -LiteralPath $resolvedRoot)) {
        Remove-Item -LiteralPath $resolvedRoot -Recurse -Force
    }
}
