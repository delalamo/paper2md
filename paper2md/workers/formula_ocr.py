"""Local formula recognition worker: one model per process, a batch of crops.

    <model env python> formula_ocr.py MODEL manifest.json out.json   (started by paper2md.equations)
    MODEL: pp-m (PP-FormulaNet_plus-M) | pp-l (PP-FormulaNet_plus-L) | pix2tex (LatexOCR)

manifest: [{"id": str, "image": path}]. Output: {"model", "environment", "results": {id: {"latex"} |
{"error"}}}. Pinned, checksummed weights under PAPER2MD_HOME/models/weights (see runtime.py), CPU,
fixed seeds, official decoding defaults; no network, no API keys.
"""
import json
import os
import random
import sys
import time
from pathlib import Path

MODELS = Path(os.environ["PAPER2MD_HOME"]) / "models"
W = MODELS / "weights"
PADDLE = {"pp-m": ("PP-FormulaNet_plus-M", "pp-m/712e6e2e4c313b1ea163be5c350127b82662c58d"),
          "pp-l": ("PP-FormulaNet_plus-L", "pp-l/0809597a77f735bfb35354edb632f2e6dff606f3")}
SEED = 20261201


def run_paddle(model, items, cache):
    sys.path.insert(0, str(MODELS / "formula-packages"))
    os.environ.update(TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
                      PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True", PADDLE_PDX_CACHE_HOME=str(cache / "paddlex"),
                      PADDLE_HOME=str(cache / "paddle"))
    import importlib.metadata as meta
    import numpy as np
    import paddle
    from paddleocr import FormulaRecognition
    name, rel = PADDLE[model]
    paddle.seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    m = FormulaRecognition(model_name=name, model_dir=str(W / rel), device="cpu",
                           cpu_threads=4, enable_mkldnn=False)
    env = {"model": name, "weights": rel, "packages": {n: meta.version(n) for n in ("paddlepaddle", "paddleocr", "paddlex")}}
    res = {}
    for it in items:
        try:
            pred = list(m.predict(input=it["image"], batch_size=1))
            res[it["id"]] = {"latex": dict(pred[0])["rec_formula"]}
        except Exception as e:  # recorded per crop; the protocol treats it as a failed reading
            res[it["id"]] = {"error": f"{type(e).__name__}: {e}"[:300]}
    return env, res


def run_pix2tex(items):
    ov = MODELS / "pix2tex-packages"
    sys.path.insert(0, str(ov))
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import importlib.metadata as meta
    import numpy as np
    import torch
    from munch import Munch
    import pix2tex.cli as cli
    from PIL import Image
    cli.clipboard.copy = lambda value: None        # library side effect on the clipboard; inference unchanged
    torch.set_num_threads(4)
    w = W / "pix2tex"
    model = cli.LatexOCR(Munch(config=str(ov / "pix2tex/model/settings/config.yaml"),
                               checkpoint=str(w / "weights.pth"), no_cuda=True, no_resize=False))
    env = {"model": "pix2tex LatexOCR", "weights": "pix2tex/weights.pth (LaTeX-OCR v0.0.1)",
           "packages": {n: meta.version(n) for n in ("pix2tex", "torch")}}
    res = {}
    for k, it in enumerate(items):
        torch.manual_seed(SEED + k)
        np.random.seed(SEED + k)
        random.seed(SEED + k)
        try:
            with torch.inference_mode():
                res[it["id"]] = {"latex": model(Image.open(it["image"]))}
        except Exception as e:
            res[it["id"]] = {"error": f"{type(e).__name__}: {e}"[:300]}
    return env, res


def main(model, manifest, out):
    items = json.loads(Path(manifest).read_text())
    cache = Path(out).resolve().parent
    t0 = time.monotonic()
    env, res = run_pix2tex(items) if model == "pix2tex" else run_paddle(model, items, cache)
    Path(out).write_text(json.dumps({"model": model, "environment": env, "seconds": round(time.monotonic() - t0, 1),
                                     "results": res}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
