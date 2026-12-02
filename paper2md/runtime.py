"""Local model runtime: one isolated Python environment plus pinned weights, created on first use.

Layout under PAPER2MD_HOME (default ~/.cache/paper2md):
  models/env/                 venv with Docling (layout model; also reads DOCX/PPTX/XLSX/images)
  models/formula-packages/    PaddleOCR overlay (PP-FormulaNet_plus-M and -L)
  models/pix2tex-packages/    pix2tex overlay (LatexOCR)
  models/weights/pp-m/<rev>/  models/weights/pp-l/<rev>/  models/weights/pix2tex/
  models/hf/                  Hugging Face cache for Docling's own layout weights

The overlays are separate --target directories because pix2tex and PaddleOCR pin incompatible
dependencies; each worker process puts only its own overlay on sys.path. Every weight file is
downloaded from a pinned revision and checked against its SHA-256 before first use.
Nothing here needs an API key.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from .util import HOME, PKG

MODELS = HOME / "models"
ENV = MODELS / "env"
FORMULA_PKGS = MODELS / "formula-packages"
PIX2TEX_PKGS = MODELS / "pix2tex-packages"
WEIGHTS = MODELS / "weights"
HF_HOME = MODELS / "hf"
WORKERS = PKG / "workers"

DOCLING = ["docling==2.150.1"]
PADDLE = ["paddlepaddle==3.3.0", "paddleocr==3.4.0"]
# pix2tex 0.1.4 with the exact dependency set it was validated with; torch, numpy, opencv, PIL
# and PyYAML come from the base environment (installed by Docling).
PIX2TEX = ["pix2tex==0.1.4", "albumentations==1.3.1", "qudida==0.0.4", "scikit-image==0.25.2",
           "scikit-learn==1.7.2", "timm==0.5.4", "x-transformers==0.15.0", "einops==0.8.1", "entmax==1.3",
           "munch==4.0.0", "imageio==2.37.0", "lazy-loader==0.4", "tifffile==2025.10.16", "joblib==1.5.2",
           "threadpoolctl==3.6.0"]

HF = "https://huggingface.co/{repo}/resolve/{rev}/{file}"
GH = "https://github.com/lukas-blecher/LaTeX-OCR/releases/download/v0.0.1/{file}"
PINS = {
    "pp-m": {"repo": "PaddlePaddle/PP-FormulaNet_plus-M", "rev": "712e6e2e4c313b1ea163be5c350127b82662c58d",
             "files": {"config.json": "aaa40c3c54b25b157c46f937043f2223874f01fc7e2060f3d1d5d08ffb9bc12f",
                       "inference.json": "8333a7f650766a748e273c550d278601dd19dfeee1c4b01038ff632f134d9884",
                       "inference.pdiparams": "f16ef9b5c8227da70d3ec969a5195f4d62c1154427b883f4d6cff07633654041",
                       "inference.yml": "87b5f3d7f2b2fe553627d77b37f496608ca150ebd0ef62d362591edca47b5538"}},
    "pp-l": {"repo": "PaddlePaddle/PP-FormulaNet_plus-L", "rev": "0809597a77f735bfb35354edb632f2e6dff606f3",
             "files": {"config.json": "44e0be0fd39b676cc409c2ef537b4a52509db55cc79bacbbe65b55fe8d64c6a4",
                       "inference.json": "ad259c4b896d99aa3479336b9121112fb40ff1ababfbf8765a3428a3b86df582",
                       "inference.pdiparams": "4245c39c181d1d21e472bc85c7434df9b23f177be46552c0542bf153addbc355",
                       "inference.yml": "afc92a2737268da0499c37b0b6741da268c369fd7424667fcfeb8fa6c7b22d30"}},
    "pix2tex": {"files": {"weights.pth": "a63d9141c53d266cb682fb5a8bd83bd5cbe283145e0e78ebdc0f895195a1dfaa",
                          "image_resizer.pth": "1c3820659985ad142b526490bb25c23d977176ac2073591b3bddada692718458"}},
}


def log(msg: str) -> None:
    print(f"[paper2md setup] {msg}", file=sys.stderr, flush=True)


def env_python() -> Path:
    """PAPER2MD_MODELS_PYTHON points at an existing interpreter that already has Docling 2.150.1."""
    if os.environ.get("PAPER2MD_MODELS_PYTHON"):
        return Path(os.environ["PAPER2MD_MODELS_PYTHON"])
    return ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def weight_dir(model: str) -> Path:
    p = PINS[model]
    return WEIGHTS / model / p["rev"] if "rev" in p else WEIGHTS / model


def _base_python() -> str:
    """An interpreter for the model environment: Python 3.10-3.12 (the range all pinned wheels cover)."""
    cands = [sys.executable] + [shutil.which(n) for n in ("python3.12", "python3.11", "python3.10")]
    for c in cands:
        if not c:
            continue
        try:
            v = subprocess.run([c, "-c", "import sys; print(sys.version_info[:2] >= (3, 10) and sys.version_info[:2] <= (3, 12))"],
                               capture_output=True, text=True, timeout=30).stdout.strip()
        except OSError:
            continue
        if v == "True":
            return c
    raise RuntimeError("the local models need Python 3.10, 3.11 or 3.12 on PATH (python3.12 recommended)")


def _pip(args: list[str]) -> None:
    subprocess.run([str(env_python()), "-m", "pip", "install", "--disable-pip-version-check", *args], check=True)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def _download(url: str, dest: Path, sha: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    log(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "paper2md"})
    with urllib.request.urlopen(req, timeout=300) as r, tmp.open("wb") as out:
        while b := r.read(1 << 20):
            out.write(b)
    got = _sha256(tmp)
    if got != sha:
        tmp.unlink()
        raise RuntimeError(f"checksum mismatch for {url}: expected {sha}, got {got}")
    tmp.rename(dest)


# ------------------------------------------------------------------ components
def has_env() -> bool:
    if os.environ.get("PAPER2MD_MODELS_PYTHON"):
        return env_python().exists()
    return env_python().exists() and (ENV / ".paper2md-docling").exists()


def ensure_env() -> None:
    if has_env():
        return
    if not env_python().exists():
        log(f"creating the local model environment in {ENV}")
        subprocess.run([_base_python(), "-m", "venv", str(ENV)], check=True)
        _pip(["--upgrade", "pip"])
    log("installing Docling (layout model, office/image readers); this takes a few minutes")
    _pip(DOCLING)
    (ENV / ".paper2md-docling").write_text(" ".join(DOCLING))


def _weights(model: str) -> None:
    d = weight_dir(model)
    mark = d / ".verified"
    if mark.exists():
        return
    p = PINS[model]
    for f, sha in p["files"].items():
        dest = d / f
        if dest.exists() and _sha256(dest) == sha:
            continue
        url = HF.format(repo=p["repo"], rev=p["rev"], file=f) if "repo" in p else GH.format(file=f)
        _download(url, dest, sha)
    mark.write_text("ok")


def ensure_formula() -> None:
    ensure_env()
    if not (FORMULA_PKGS / ".paper2md-ok").exists():
        log("installing PaddleOCR (PP-FormulaNet_plus) into its own overlay")
        _pip(["--target", str(FORMULA_PKGS), "--upgrade", *PADDLE])
        (FORMULA_PKGS / ".paper2md-ok").write_text(" ".join(PADDLE))
    _weights("pp-m")
    _weights("pp-l")


def ensure_pix2tex() -> None:
    ensure_env()
    if not (PIX2TEX_PKGS / ".paper2md-ok").exists():
        log("installing pix2tex into its own overlay")
        _pip(["--target", str(PIX2TEX_PKGS), "--upgrade", "--no-deps", *PIX2TEX])
        (PIX2TEX_PKGS / ".paper2md-ok").write_text(" ".join(PIX2TEX))
    _weights("pix2tex")


def ensure_all() -> None:
    ensure_env()
    ensure_formula()
    ensure_pix2tex()
    warm_layout()
    ensure_browser()


def warm_layout() -> None:
    """Docling fetches its layout weights on first use: run one layout pass on a one-page PDF now,
    so the exact weights the pipeline uses land in models/hf and later runs need no download."""
    import fitz
    log("fetching Docling layout weights (one layout pass on a test page)")
    work = HOME / "cache" / "warmup"
    work.mkdir(parents=True, exist_ok=True)
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Figure 1. Warm-up page.", fontsize=11)
    pdf.save(work / "warmup.pdf")
    p = run_worker("docling_layout.py", [str(work / "warmup.pdf"), str(work / "warmup.json")], timeout=1800)
    if p.returncode:
        raise RuntimeError("Docling layout warm-up failed: " + p.stderr[-600:])


def ensure_browser() -> None:
    """Headless Chromium for static snapshots of dynamic web figures (Playwright's own download)."""
    log("installing headless Chromium for web-figure snapshots")
    subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], check=False)


def worker_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "OPENROUTER_API_KEY")}
    env.update(HF_HOME=str(HF_HOME), PAPER2MD_HOME=str(HOME), TOKENIZERS_PARALLELISM="false")
    return env


def run_worker(script: str, args: list[str], timeout: int = 7200) -> subprocess.CompletedProcess:
    """Run one worker script in the model environment (never with the API key in its environment)."""
    ensure_env()
    return subprocess.run([str(env_python()), str(WORKERS / script), *args], env=worker_env(),
                          capture_output=True, text=True, timeout=timeout)


def status() -> dict:
    return {"home": str(HOME), "env": has_env(),
            "formula_overlay": (FORMULA_PKGS / ".paper2md-ok").exists(),
            "pix2tex_overlay": (PIX2TEX_PKGS / ".paper2md-ok").exists(),
            "weights": {m: (weight_dir(m) / ".verified").exists() for m in PINS}}
