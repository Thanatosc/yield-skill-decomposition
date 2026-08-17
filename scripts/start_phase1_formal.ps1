param(
    [string]$RunId = "iowa_corn_formal_20260812"
)

$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$stdout = Join-Path $projectRoot ".tmp\phase1_formal_stdout.log"
$stderr = Join-Path $projectRoot ".tmp\phase1_formal_stderr.log"
$command = @"
Set-Location -LiteralPath '$projectRoot'
`$env:PYTHONPATH='.'
& '$python' 'scripts\run_phase1_kill_test.py' --run-id '$RunId' 1>> '$stdout' 2>> '$stderr'
"@

$encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($command))
$process = Start-Process powershell.exe -ArgumentList @(
    "-NoLogo",
    "-NoProfile",
    "-NonInteractive",
    "-EncodedCommand",
    $encoded
) -WindowStyle Hidden -PassThru

[pscustomobject]@{
    Pid = $process.Id
    RunId = $RunId
    Stdout = $stdout
    Stderr = $stderr
}
