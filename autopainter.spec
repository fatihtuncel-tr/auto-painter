# PyInstaller spec — builds the portable Windows app (CPU modes, no PyTorch bundled).
#   pyinstaller autopainter.spec --noconfirm
# AI GPU engines stay optional: users who want them run from source with PyTorch installed.
block_cipher = None

a = Analysis(
    ["app.py"],
    pathex=["."],
    datas=[("models/README.txt", "models"), ("LICENSE", "."), ("README.md", "."), ("README.tr.md", ".")],
    hiddenimports=["PIL._tkinter_finder"],
    excludes=["torch", "torchvision", "torchaudio", "ultralytics", "matplotlib", "scipy", "pandas", "IPython"],
    cipher=block_cipher,
)
pyz = PYZ(a.pure, cipher=block_cipher)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AutoPainterStudio",
    console=False,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="AutoPainterStudio", upx=False)
