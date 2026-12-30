param([Parameter(Mandatory=$true)][string]$Target)
$ErrorActionPreference = 'Stop'
$Source = (Resolve-Path $PSScriptRoot).Path
$Target = (Resolve-Path -LiteralPath $Target).Path
if ($Source -eq $Target -or $Source.StartsWith($Target+'\',[StringComparison]::OrdinalIgnoreCase) -or $Target.StartsWith($Source+'\',[StringComparison]::OrdinalIgnoreCase)) { throw 'Extract the new package to a separate folder, outside the existing project.' }
if (!(Test-Path -LiteralPath (Join-Path $Target 'bayberry_app\app.py')) -or !(Test-Path -LiteralPath (Join-Path $Target 'src\train.py'))) { throw 'Target is not an existing Bayberry project.' }
$Backup = Join-Path $Target ('_backup_before_B01_'+(Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
New-Item -ItemType Directory -Path $Backup | Out-Null
$Items = @('.vscode','bayberry_app','configs','data','docs','examples','models','results','src','tests','.gitignore','README.md','predict.py','requirements.txt','setup_windows.bat','run_windows.bat','run_lan_windows.bat')
$Moved = @(); $Copied = @()
try {
    foreach ($Item in $Items) {
        $From = Join-Path $Source $Item; $To = Join-Path $Target $Item
        if (!(Test-Path -LiteralPath $From)) { throw "Source missing: $Item" }
        if (Test-Path -LiteralPath $To) { Move-Item -LiteralPath $To -Destination (Join-Path $Backup $Item); $Moved += $Item }
        $Copied += $Item
        Copy-Item -LiteralPath $From -Destination $To -Recurse -Force
    }
    Write-Host "Updated: $Target"
    Write-Host "Original files preserved in: $Backup"
    Write-Host 'Preserved .venv, images, weights, runs. Launch run_windows.bat from the existing project.'
} catch {
    foreach ($Item in $Copied) { $To=Join-Path $Target $Item; if(Test-Path -LiteralPath $To){Remove-Item -LiteralPath $To -Recurse -Force} }
    foreach ($Item in $Moved) { Move-Item -LiteralPath (Join-Path $Backup $Item) -Destination (Join-Path $Target $Item) }
    throw
}
