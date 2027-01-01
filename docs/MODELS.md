# Model files and test inputs

The Windows executable looks in studio/models and then its bundled runtime. Use trusted files only. Local substitutes take precedence. Uploaded assets cannot be used as model paths. Source installs use python packaging/models.py to prepare build/models. The first download needs access to GitHub and Hugging Face.

| Component | Use | Upstream |
|---|---|---|
| Whisper tiny | Offline word transcription through CTranslate2 | [faster-whisper tiny](https://huggingface.co/Systran/faster-whisper-tiny), [Whisper](https://github.com/openai/whisper) |
| U²-Net small | Salient foreground mask | [U²-Net](https://github.com/xuebinqin/U-2-Net), [rembg release](https://github.com/danielgatis/rembg/releases/tag/v0.0.0) |
| RIFE 4.9 | Intermediate frame synthesis | [ONNX model card](https://huggingface.co/edgetools/rife) |
| YOLOX | Object labels and box estimates | [OpenCV Zoo detector](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox) |
| BiRefNet lite | Stronger outlines of people for `CUTOUT ... QUALITY ultra`, meant for computers with a graphics card. Optional, 224 MB, MIT. Install with python packaging/models.py --cutout | [ONNX conversion](https://huggingface.co/onnx-community/BiRefNet_lite-ONNX), [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) |
| SigLIP 2 base, 224 px, 8-bit | Finding shots by description. Optional, 412 MB, Apache-2.0. Install with python packaging/models.py --search | [ONNX conversion](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX), [Google model](https://huggingface.co/google/siglip2-base-patch16-224) |

Eyes and faces are found with the Haar cascades that OpenCV brings along, and with measurements of HyperCut itself. No model is needed for shapes, circles and eyes.

The package includes upstream license notices under notices/. Review all third-party terms and the suitability of the training data before distributing a product. The models infer locally. Remote assistants may need access to review media to interpret it. Avoid sending private data without consent.

For the same integration tests, place the [OpenAI Whisper test recording](https://github.com/openai/whisper/blob/main/tests/jfk.flac) in build/jfk.flac and [OpenCV basketball test image](https://github.com/opencv/opencv/blob/4.x/samples/data/basketball1.png) in build/people.png. Neither test asset is in the ZIP. Set HC_BROWSER to a Chromium executable and install Playwright in the source environment. Run python -m pytest tests -q. Additional platform tests require the relevant hardware. The desktop binary can be tested from the packaged ZIP with python packaging/verify.py.