$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    python -m venv .venv
}

.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install `
    numpy==2.2.6 `
    Pillow==11.3.0 `
    opencv-contrib-python==4.12.0.88 `
    onnxruntime==1.25.0 `
    PySide6==6.12.1 `
    pyinstaller

.\.venv\Scripts\pyinstaller --clean --noconfirm Matmoc.spec
Get-Item "dist\Matmoc.exe" | Select-Object Name, @{Name='SizeMB';Expression={[math]::Round($_.Length / 1MB, 2)}}
