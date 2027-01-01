# Third-party software

HyperCut uses the packages below. They are not part of this repository. `pip` installs them, and the Windows archive bundles them with their licence texts under `notices/`.

This list was read from the metadata of the installed packages by `python packaging/licences.py --write`. It is an inventory, not legal advice. Review the licences, and those of the codecs, before you distribute a build.

HyperCut itself has no licence yet. See [README](README.md#licence).

## Needed to run

| Package | Version | Licence | Note |
|---|---|---|---|
| annotated-doc | 0.0.7 | MIT |  |
| annotated-types | 0.8.0 | MIT |  |
| anyio | 4.16.0 | MIT |  |
| attrs | 26.1.0 | MIT |  |
| **av** | 19.1.0 | BSD-3-Clause | Its wheel bundles FFmpeg libraries under the LGPL and further codec licences. |
| **brotli** | 1.2.1 | MIT |  |
| certifi | 2026.11.20 | MPL-2.0 |  |
| click | 8.5.1 | BSD-3-Clause |  |
| colorama | 0.4.6 | BSD |  |
| ctranslate2 | 4.9.4 | MIT |  |
| **fastapi** | 0.168.4 | MIT |  |
| **faster-whisper** | 1.2.1 | MIT | The code is MIT. Whisper model weights have their own notice. |
| **filelock** | 4.7.0 | MIT |  |
| flatbuffers | 26.12.11 | Apache 2.0 |  |
| **fonttools** | 4.69.1 | MIT |  |
| **freetype-py** | 2.5.1 | BSD-3-Clause |  |
| fsspec | 2026.9.0 | BSD-3-Clause |  |
| h11 | 0.16.0 | MIT |  |
| hf-xet | 1.8.2 | Apache-2.0 |  |
| httpcore | 1.0.9 | BSD-3-Clause |  |
| httpcore2 | 2.18.2 | BSD-3-Clause |  |
| **httpx** | 0.29.0 | BSD-3-Clause |  |
| httpx-sse | 0.4.3 | MIT |  |
| **httpx2** | 2.18.2 | BSD-3-Clause |  |
| huggingface_hub | 2.8.0 | Apache-2.0 |  |
| idna | 3.22 | BSD-3-Clause |  |
| **imageio-ffmpeg** | 0.8.2 | BSD-2-Clause | Downloads or bundles an FFmpeg program. Builds with x264 or x265 are GPL. |
| jsonschema | 4.26.0 | MIT |  |
| jsonschema-specifications | 2025.9.1 | MIT |  |
| **mcp** | 1.30.0 | MIT |  |
| **numpy** | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |  |
| **onnxruntime** | 1.32.0 | MIT |  |
| **opencv-python-headless** | 4.13.0.92 | Apache-2.0 | Bundles FFmpeg libraries. See LICENSE-3RD-PARTY.txt in the package. |
| opentelemetry-api | 1.46.2 | Apache-2.0 |  |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause |  |
| **pillow** | 13.0.0 | MIT-CMU |  |
| protobuf | 7.37.1 | BSD-3-Clause |  |
| pydantic | 2.14.4 | MIT |  |
| pydantic_core | 2.50.5 | MIT |  |
| pydantic-settings | 2.16.4 | MIT |  |
| PyJWT | 2.15.1 | MIT |  |
| **pysubs2** | 1.9.1 | MIT |  |
| **python-bidi** | 0.6.12 | LGPL-3.0-or-later | Copyleft for changes to the library itself. Keep it replaceable. |
| python-dotenv | 1.2.4 | BSD-3-Clause |  |
| **python-multipart** | 0.0.37 | Apache-2.0 |  |
| pywin32 | 312 | PSF |  |
| PyYAML | 6.0.5 | MIT |  |
| referencing | 0.37.0 | MIT |  |
| **rlottie-python** | 1.3.8 | LGPL-2.1 | Copyleft for changes to the library itself. Keep it replaceable. |
| rpds-py | 2026.9.1 | MIT |  |
| **scipy** | 1.18.1 | BSD |  |
| sse-starlette | 4.0.1 | BSD-3-Clause |  |
| starlette | 1.11.2 | BSD-3-Clause |  |
| tokenizers | 0.23.3 | Apache Software |  |
| tqdm | 4.70.2 | MPL-2.0 AND MIT |  |
| truststore | 0.10.5 | MIT |  |
| typing_extensions | 4.16.0 | PSF-2.0 |  |
| typing-inspection | 0.4.5 | MIT |  |
| **uharfbuzz** | 0.57.0 | Apache License 2.0 |  |
| **uvicorn** | 0.58.0 | BSD-3-Clause |  |
| **websockets** | 17.4 | BSD-3-Clause |  |
| **zopfli** | 0.4.3 | Apache-2.0 |  |

## Needed only to test or build

| Package | Version | Licence | Note |
|---|---|---|---|
| altgraph | 0.17.5 | MIT |  |
| greenlet | 3.5.6 | MIT AND PSF-2.0 |  |
| iniconfig | 2.3.1 | MIT |  |
| pefile | 2024.8.26 | MIT |  |
| **playwright** | 1.66.1 | Apache-2.0 |  |
| pluggy | 1.7.0 | MIT |  |
| Pygments | 2.21.1 | BSD-2-Clause |  |
| **pyinstaller** | 6.22.3 | GPL-2.0-or-later with an exception for the programs it builds | Build tool. Its exception allows any licence for the finished program. |
| pyinstaller-hooks-contrib | 2026.11 | Apache Software |  |
| **pytest** | 9.2.0 | MIT |  |
| pywin32-ctypes | 0.2.3 | BSD-3-Clause |  |
| **ruff** | 0.17.8 | MIT |  |
| setuptools | 84.2.1 | MIT |  |

Names in bold are named in the requirements files. The others are needed by them.

## Models and programs

| Item | Licence | Use |
|---|---|---|
| Whisper tiny weights | MIT | Speech recognition. Downloaded by packaging/models.py, bundled in the Windows build |
| U²-Net small weights | Apache-2.0 | Foreground cutout. Downloaded by packaging/models.py, bundled in the Windows build |
| RIFE 4.9 weights | MIT | Frame interpolation. Downloaded by packaging/models.py, bundled in the Windows build |
| YOLOX weights | Apache-2.0 | Object detection. Downloaded by packaging/models.py, bundled in the Windows build |
| SigLIP 2 base weights | Apache-2.0 | Finding shots by description. Optional download, never bundled |
| FFmpeg program | LGPL or GPL, by build | Encoding. From the system, or the one inside imageio-ffmpeg |
| Real-ESRGAN ncnn Vulkan program and anime model | BSD-3-Clause | Only for EXPORT ... BEST. From the computer, never bundled |
| rife-ncnn-vulkan program and RIFE 4.x models | MIT | Only for EXPORT ... BEST. From the computer, never bundled |

Fonts are never bundled. HyperCut reads the fonts that are installed on the computer or in the folder you choose.
