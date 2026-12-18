$ErrorActionPreference = 'Continue'
$projectDir = $PSScriptRoot
$projectPython = Join-Path (Split-Path $projectDir -Parent) '.venv\Scripts\python.exe'
Push-Location $projectDir
try {
    & $projectPython -m PyInstaller --noconfirm --onedir --name MarkIII --distpath WindowsWristFit --workpath build --specpath build --collect-all panda3d --collect-all simplepbr --collect-data mediapipe --exclude-module jax --exclude-module jaxlib --exclude-module IPython --exclude-module pytest --add-data "$projectDir\MarkIII.glb;." --add-data "$projectDir\look\Studio.env;look" desktop.py
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller build failed.' }
    Copy-Item -LiteralPath settings.json -Destination 'WindowsWristFit\MarkIII\settings.json' -Force
    Copy-Item -LiteralPath THIRD_PARTY.md -Destination 'WindowsWristFit\MarkIII\THIRD_PARTY.md' -Force
    $sitePackages = Join-Path (Split-Path (Split-Path $projectPython -Parent) -Parent) 'Lib\site-packages'
    foreach ($distribution in Get-ChildItem -LiteralPath $sitePackages -Directory -Filter '*.dist-info') {
        $licenseFiles = @(Get-ChildItem -LiteralPath $distribution.FullName -File -Recurse |
            Where-Object { $_.Name -match '^(LICEN[CS]E|COPYING|NOTICE|COPYRIGHT)' })
        if ($licenseFiles.Count -gt 0) {
            $licenseRoot = Join-Path 'WindowsWristFit\MarkIII\licenses' $distribution.Name
            foreach ($licenseFile in $licenseFiles) {
                $relativePath = $licenseFile.FullName.Substring($distribution.FullName.Length + 1)
                $target = Join-Path $licenseRoot $relativePath
                New-Item -ItemType Directory -Force (Split-Path $target -Parent) | Out-Null
                Copy-Item -LiteralPath $licenseFile.FullName -Destination $target -Force
            }
        }
    }
    & '.\WindowsWristFit\MarkIII\MarkIII.exe' --verify
    if ($LASTEXITCODE -ne 0) { throw 'Windows executable verification failed.' }
} finally {
    Pop-Location
}



