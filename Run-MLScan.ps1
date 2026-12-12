[CmdletBinding()]
param(
    [ValidateSet('Prepare','Run','Resume','Export','Smoke')]
    [string]$Mode = 'Prepare',
    [ValidateRange(1,8)][int]$Workers = 4,
    [ValidateRange(1,48)][double]$Hours = 44,
    [string]$RunDirectory = '',
    [string]$Distro = 'Ubuntu-24.04'
)
$ErrorActionPreference = 'Stop'
$linuxRoot = (& wsl.exe -d $Distro --exec wslpath -a -u $PSScriptRoot).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve workspace in WSL.' }
$logDir = Join-Path $PSScriptRoot 'results\ml_launcher_logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir ((Get-Date -Format 'yyyyMMdd_HHmmss_fff') + '_' + $Mode + '.log')
$operation = $Mode.ToLower()
if ($Mode -eq 'Resume') { $operation = 'run' }
$pythonArgs = @('scripts/ml_scan.py',$operation,'--workers',"$Workers",'--hours',"$Hours")
if ($RunDirectory) {
    $linuxRun = (& wsl.exe -d $Distro --exec wslpath -a -u $RunDirectory).Trim()
    if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve run directory.' }
    $pythonArgs += @('--directory',$linuxRun)
}
$savedPreference = $ErrorActionPreference
$exitCode = $null
try {
    $ErrorActionPreference = 'Continue'
    & wsl.exe -d $Distro --cd $linuxRoot --exec env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 @pythonArgs 2>&1 |
        ForEach-Object {
            if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.Exception.Message }
            else { $_.ToString() }
        } | Tee-Object -FilePath $logFile -ErrorAction Stop
    $exitCode = $LASTEXITCODE
}
finally { $ErrorActionPreference = $savedPreference }
if ($null -eq $exitCode -or $exitCode -ne 0) {
    throw "ML scan exited with code $exitCode. Review $logFile and quality_review.json."
}
Write-Host "Finished. Logs: $logFile"
