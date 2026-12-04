param(
    [Parameter(Mandatory = $true)]
    [string]$Endpoint,

    [Parameter(Mandatory = $true)]
    [string]$Bucket,

    [string]$Prefix = "codex-bridge/fire-detection-910b",
    [string]$Alias = "aihuanxin"
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$mcBin = Join-Path $repoRoot "tools\minio\mc.exe"
$secretsDir = Join-Path $repoRoot ".secrets"
$mcConfigDir = Join-Path $secretsDir "mc"
$keyPath = Join-Path $secretsDir "bridge_hmac.key"
$configPath = Join-Path $secretsDir "aihuanxin_oss_bridge.json"

if (-not (Test-Path -LiteralPath $mcBin -PathType Leaf)) {
    throw "MinIO Client was not found at $mcBin"
}
if ($Endpoint -notmatch '^https://[^\s]+$') {
    throw "Endpoint must be an HTTPS URL."
}
if ($Bucket -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]*$') {
    throw "Bucket contains unsupported characters."
}
if ($Prefix -notmatch '^[A-Za-z0-9._/-]+$' -or $Prefix.Contains('..')) {
    throw "Prefix contains unsupported characters."
}

New-Item -ItemType Directory -Force -Path $secretsDir, $mcConfigDir | Out-Null

$accessKey = Read-Host "OSS AccessKey"
$secretSecure = Read-Host "OSS SecretKey (input is hidden)" -AsSecureString
$secretPtr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secretSecure)
try {
    $secretKey = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($secretPtr)
    & $mcBin --config-dir $mcConfigDir alias set $Alias $Endpoint $accessKey $secretKey --api S3v4 --path on
    if ($LASTEXITCODE -ne 0) {
        throw "mc alias set failed with exit code $LASTEXITCODE"
    }
}
finally {
    if ($secretPtr -ne [IntPtr]::Zero) {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($secretPtr)
    }
    $secretKey = $null
    $secretSecure = $null
    $accessKey = $null
}

$randomBytes = New-Object byte[] 32
$randomGenerator = [Security.Cryptography.RandomNumberGenerator]::Create()
try {
    $randomGenerator.GetBytes($randomBytes)
}
finally {
    $randomGenerator.Dispose()
}
$hmacKey = [Convert]::ToHexString($randomBytes).ToLowerInvariant()
[IO.File]::WriteAllText($keyPath, $hmacKey, [Text.UTF8Encoding]::new($false))

$config = [ordered]@{
    bridge_id = "fire-detection-910b"
    remote_base = "$Alias/$Bucket/$Prefix"
    hmac_key_file = "bridge_hmac.key"
    mc_bin = "tools/minio/mc.exe"
    mc_config_dir = "mc"
}
$configJson = ($config | ConvertTo-Json) + [Environment]::NewLine
[IO.File]::WriteAllText($configPath, $configJson, [Text.UTF8Encoding]::new($false))

& $mcBin --config-dir $mcConfigDir ls "$Alias/$Bucket" | Select-Object -First 20
if ($LASTEXITCODE -ne 0) {
    throw "The alias was saved, but listing the bucket failed. Check endpoint, bucket, and permissions."
}

Write-Host "Local bridge configuration is ready: $configPath"
Write-Host "Copy the following HMAC value into /root/work/.codex_bridge_hmac on the official instance:"
Write-Host $hmacKey
