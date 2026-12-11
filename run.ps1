param([int]$Port = 8765, [switch]$Demo)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$runtimeCandidates = @(
    'python',
    'python3',
    'py'
)
$chosenRuntime = $null
foreach ($candidate in $runtimeCandidates) {
    try {
        & $candidate -c 'import sys; assert sys.version_info >= (3, 10)' 2>$null
        if ($LASTEXITCODE -eq 0) { $chosenRuntime = $candidate; break }
    } catch { }
}
if (-not $chosenRuntime) { throw 'Python 3.10 or newer is required. Install Python, then run python -m chainfinder serve.' }
$launchArgs = @('-m', 'chainfinder', 'serve', '--port', $Port)
if ($Demo) { $launchArgs += '--demo' }
elseif (Test-Path 'pipeline/runs/materials-pilot-atco-002/verification_responses.jsonl') {
    $launchArgs += @('--run-dir', 'pipeline/runs/materials-pilot-atco-002')
}
& $chosenRuntime @launchArgs
