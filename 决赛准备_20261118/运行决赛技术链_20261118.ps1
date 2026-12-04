param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$ArchiveRepro,
    [Parameter(Mandatory=$true)][string]$RunDirectory,
    [string]$ResumePrefix,
    [string]$AdditionalResumePrefix
)

$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
if (Test-Path -LiteralPath $RunDirectory) { throw "运行目录已存在：$RunDirectory" }
$null = [IO.Directory]::CreateDirectory($RunDirectory)
$log = Join-Path $RunDirectory '状态_20261118.log'

function Report([string]$Message) {
    $line = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz') + ' ' + $Message
    Add-Content -LiteralPath $log -Value $line -Encoding utf8
    Write-Output $line
}

function Invoke-CheckedPython([string]$Label, [string[]]$Arguments) {
    Report $Label
    $resultLog = Join-Path $RunDirectory ($Label + '_20261118.log')
    & $Python @Arguments 2>&1 | Tee-Object -FilePath $resultLog
    $exit = $LASTEXITCODE
    if ($exit -ne 0) {
        throw "$Label failed ($exit). See $resultLog"
    }
}

try {
    Report 'WAIT_FOR_DEPENDENCIES'
    $deadline = (Get-Date).AddMinutes(90)
    $library = Join-Path (Split-Path -Parent (Split-Path -Parent $Python)) 'Lib/site-packages'
    $needed = @('torch-2.11.0+cu128.dist-info', 'torchvision-0.26.0+cu128.dist-info',
                'transformers-4.57.6.dist-info', 'numpy-2.4.4.dist-info', 'pillow-12.2.0.dist-info',
                'huggingface_hub-0.36.2.dist-info', 'safetensors-0.8.0.dist-info')
    while ($true) {
        $missing = @($needed | Where-Object { !(Test-Path -LiteralPath (Join-Path $library $_)) })
        if ($missing.Count -eq 0) { break }
        if ((Get-Date) -ge $deadline) { throw ('依赖安装超时：' + ($missing -join ', ')) }
        Start-Sleep -Seconds 20
    }
    Invoke-CheckedPython 'PIP_CHECK' @('-m', 'pip', 'check')
    $anchor = Join-Path $RunDirectory '原前向对照_20261118.json'
    Invoke-CheckedPython 'GPU_ANCHOR' @('-B', (Join-Path $PSScriptRoot '核对原模型前向_20261118.py'), '--archive-model-and-repro', $ArchiveRepro, '--output', $anchor)
    $smoke = Join-Path $RunDirectory 'smoke_20261118'
    $runner = Join-Path $PSScriptRoot '运行决赛自测_20261118.py'
    Invoke-CheckedPython 'GPU_SMOKE' @('-B', $runner, 'smoke', '--out', $smoke)
    $fullArgs = @('-B', $runner, 'full', '--out', (Join-Path $RunDirectory 'full_20261118'))
    if ($ResumePrefix) { $fullArgs += @('--resume-prefix', $ResumePrefix) }
    if ($AdditionalResumePrefix) { $fullArgs += @('--resume-prefix', $AdditionalResumePrefix) }
    Invoke-CheckedPython 'SELF_TEST_200' $fullArgs
    Invoke-CheckedPython 'TECHNICAL_SEAL' @('-B', (Join-Path $PSScriptRoot '封存决赛技术材料_20261118.py'), '--anchor', $anchor, '--smoke', (Join-Path $smoke '工程冒烟回执_20261118.json'))
    Report 'TECHNICAL_READY_SIGNATURE_AND_TEAM_FORM_PENDING'
} catch {
    Report ('STOPPED ' + $_.Exception.Message)
    exit 1
}
