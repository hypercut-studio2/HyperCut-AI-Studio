"""Fetch the fixed model files that the desktop program contains.

--search adds the model for FIND, --cutout a stronger one for exact cut-outs on a computer with a graphics card."""

from pathlib import Path
from hashlib import sha256
from urllib.request import urlopen
import sys
from faster_whisper.utils import download_model

target = Path(__file__).resolve().parents[1] / "build/models"
target.mkdir(exist_ok=True, parents=True)


def search_model():
    """Optional, 412 MB, Apache-2.0. Enables FIND."""
    base = (
        "https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/"
        "dedd1e35000301332db9d8d769b3c0f9d5af72ad/"
    )
    files = {
        "onnx/vision_model_quantized.onnx": "5f2b401c1a4fc095702a5d45348e17ad46c4f87064085365b43c6e8eaa5c0070",
        "onnx/text_model_quantized.onnx": "3a0603d3a00c05a80a6ded4743c16aaac7b1e62cdcc7e362e7ce418659b96400",
        "tokenizer.json": "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
    }
    folder = target / "siglip2"
    folder.mkdir(exist_ok=True)
    for name, digest in files.items():
        dest = folder / Path(name).name
        if not dest.is_file():
            part, seen = dest.with_suffix(".part"), sha256()
            with urlopen(base + name, timeout=120) as r, part.open("wb") as f:
                while block := r.read(1 << 20):
                    seen.update(block)
                    f.write(block)
            if seen.hexdigest() != digest:
                part.unlink()
                raise ValueError("Unexpected search model file " + name)
            part.replace(dest)
    print("FIND is ready")


def cutout_model():
    """Optional, 224 MB, MIT. BiRefNet lite looks at 1024 pixels instead of 320. CUTOUT ... QUALITY ultra uses it."""
    dest, seen = target / "cutout-hq.onnx", sha256()
    if not dest.is_file():
        part = dest.with_suffix(".part")
        base = "https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/f82954f197e4671c1934c01d7dd85b9687c011b9/"
        with urlopen(base + "onnx/model.onnx", timeout=120) as r, part.open("wb") as f:
            while block := r.read(1 << 20):
                seen.update(block)
                f.write(block)
        if seen.hexdigest() != "5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333":
            part.unlink()
            raise ValueError("Unexpected cut-out model")
        part.replace(dest)
    print("The stronger cut-out model is ready. Copy build/models/cutout-hq.onnx into studio/models/ to use it with the Windows program")


if "--search" in sys.argv or "--cutout" in sys.argv:
    if "--search" in sys.argv:
        search_model()
    if "--cutout" in sys.argv:
        cutout_model()
    raise SystemExit
path = target / "u2netp.onnx"
if not path.exists():
    with urlopen(
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
        timeout=90,
    ) as response:
        data = response.read()
    if (
        sha256(data).hexdigest()
        != "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"
    ):
        raise ValueError("Unexpected segmentation model")
    path.write_bytes(data)
if not (target / "tiny/model.bin").exists():
    download_model("tiny", output_dir=str(target / "tiny"))
for name, remote in [("rife49.onnx", "rife49.onnx"), ("RIFE-LICENSE.txt", "LICENSE")]:
    output = target / name
    if not output.is_file():
        with urlopen(
            "https://huggingface.co/edgetools/rife/resolve/main/" + remote, timeout=120
        ) as response:
            output.write_bytes(response.read())
    if (
        name.endswith(".onnx")
        and sha256(output.read_bytes()).hexdigest()
        != "76e4cef9ab42fa7dd4e8f6e4aba47462051e3faa969e4bca6479784fbab0ac6f"
    ):
        raise ValueError("Unexpected RIFE artifact")
for name, url in [
    (
        "yolox.onnx",
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx",
    ),
    (
        "YOLOX-LICENSE.txt",
        "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/object_detection_yolox/LICENSE",
    ),
]:
    dest = target / name
    if not dest.exists():
        with urlopen(url, timeout=120) as response:
            dest.write_bytes(response.read())
    if (
        name.endswith(".onnx")
        and sha256(dest.read_bytes()).hexdigest()
        != "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
    ):
        raise ValueError("Unexpected detector artifact")
for name, url in [
    (
        "WHISPER-LICENSE.txt",
        "https://raw.githubusercontent.com/openai/whisper/main/LICENSE",
    ),
    (
        "U2NET-LICENSE.txt",
        "https://raw.githubusercontent.com/xuebinqin/U-2-Net/master/LICENSE",
    ),
]:
    if not (target / name).exists():
        with urlopen(url, timeout=90) as response:
            (target / name).write_bytes(response.read())
