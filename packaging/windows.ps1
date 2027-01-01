$ErrorActionPreference="Stop"
Set-Location (Split-Path $PSScriptRoot)
$python=".venv\Scripts\python.exe"
$version = & $python -c "from dsl.schema import VERSION; print(VERSION)"
& $python packaging/models.py
if ($LASTEXITCODE) { throw "Models missing" }
& $python -m PyInstaller --noconfirm --clean --onedir --name HyperCut --distpath "build/windows-$version" --workpath "build/work-$version" --specpath "build/work-$version" --paths . --add-data "$PWD\web;web" --add-data "$PWD\engine\templates;engine/templates" --collect-data cv2 --collect-all imageio_ffmpeg --collect-binaries freetype --collect-submodules uvicorn --collect-submodules fontTools.ttLib.tables --copy-metadata mcp --exclude-module playwright --exclude-module pytest --exclude-module tkinter --exclude-module rembg --collect-binaries rlottie_python --collect-binaries onnxruntime --collect-binaries ctranslate2 --collect-data faster_whisper --copy-metadata faster-whisper --copy-metadata huggingface-hub --add-data "$PWD\build\models\yolox.onnx;models" --add-data "$PWD\build\models\rife49.onnx;models" --add-data "$PWD\build\models\u2netp.onnx;models" --add-data "$PWD\build\models\tiny\*.*;models/tiny" launcher.py
if ($LASTEXITCODE) { throw "Windows build failed" }
