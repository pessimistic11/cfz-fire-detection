param(
    [Parameter(Mandatory=$true)][string]$File,
    [string]$Stem = 'page',
    [int[]]$Pages = @()
)
$ErrorActionPreference = 'Stop'
$chosen = (Resolve-Path -LiteralPath $File).Path
$qa = (Join-Path $PSScriptRoot 'qa')
$ppt = New-Object -ComObject PowerPoint.Application
$deck = $null
try {
    $deck = $ppt.Presentations.Open($chosen,-1,0,0)
    if (!$Pages.Count) { $Pages = (1..$deck.Slides.Count) }
    foreach ($page in $Pages) {
        $deck.Slides.Item($page).Export((Join-Path $qa ('{0}-{1:00}.png' -f $Stem,$page)),'PNG',1280,720)
    }
    Write-Output ("Rendered " + $Pages.Count + " slides")
} finally {
    if ($null -ne $deck) { $deck.Close() }
}