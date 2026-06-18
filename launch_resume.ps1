# Auto-resume launcher for UWG GSA pipeline.
# Used by the "UWG_GSA_AutoResume" scheduled task and for manual relaunch.
# Safe to run multiple times: skips launch if a pipeline process is already alive.

$ErrorActionPreference = "Stop"
$pipelineDir = "D:\These\Article 2\uwg_gsa_pipeline"
$venvPython  = "$pipelineDir\.venv\Scripts\python.exe"
$pidFile     = "$pipelineDir\results\run.pid"
$stdoutLog   = "$pipelineDir\results\stdout.log"
$stderrLog   = "$pipelineDir\results\stderr.log"

# Skip launch if a previous pipeline orchestrator is still running.
if (Test-Path $pidFile) {
    $existingPid = [int](Get-Content $pidFile -ErrorAction SilentlyContinue)
    if ($existingPid -and (Get-Process -Id $existingPid -ErrorAction SilentlyContinue)) {
        Write-Output "Pipeline already running (PID $existingPid). Skipping relaunch."
        exit 0
    }
}

$proc = Start-Process `
  -FilePath $venvPython `
  -ArgumentList "run_weekend.py", "--cores", "4" `
  -WorkingDirectory $pipelineDir `
  -WindowStyle Hidden `
  -RedirectStandardOutput $stdoutLog `
  -RedirectStandardError  $stderrLog `
  -PassThru
$proc.Id | Out-File -FilePath $pidFile -Encoding ascii
Write-Output ("Launched pipeline PID {0} at {1}" -f $proc.Id, (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
