# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_dynamic_libs

onnx_binaries = collect_dynamic_libs("onnxruntime")

a = Analysis(
    ["desktop.py"],
    pathex=["."],
    binaries=onnx_binaries,
    datas=[
        ("models/det_10g.onnx", "models"),
        ("models/w600k_r50.onnx", "models"),
        ("assets/matmoc.ico", "assets"),
    ],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "mediapipe",
        "fastapi",
        "uvicorn",
        "starlette",
        "pydantic",
        "tkinter",
        "pytest",
        "unittest",
        "torch",
        "tensorflow",
        "matplotlib",
        "scipy",
        "sklearn",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineQuick",
        "PySide6.QtQuick",
        "PySide6.QtQml",
        "PySide6.QtPdf",
        "PySide6.Qt3DCore",
        "PySide6.QtMultimedia",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="Matmoc",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon="assets/matmoc.ico",
)
