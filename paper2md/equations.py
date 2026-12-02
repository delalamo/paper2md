"""Equations that exist only as images: local OCR by two models, escalation to a third.

Protocol (per equation crop):
  A = PP-FormulaNet_plus-M, B = pix2tex. Both read the crop.
  1. A and B agree (identical after normalisation, both parse in KaTeX) → accept A.
  2. Otherwise L = PP-FormulaNet_plus-L reads the crop:
       L agrees with A → accept A;  L agrees with B → accept B;
       L proposes a third reading → no reading is accepted; the caller keeps its own provisional
       text and flags the equation for the final check, with all candidates and the crop identity
       in the record. Never accepted silently.
All models run locally from the pinned model runtime (runtime.py; no API cost); results are cached by crop hash.
"""
from __future__ import annotations

import json
import re

from .checks import tex_tokens
from .texjs import katex_check
from .util import CACHE, sha256_bytes

NAMES = {"pp-m": "PP-FormulaNet_plus-M", "pix2tex": "pix2tex", "pp-l": "PP-FormulaNet_plus-L"}

EQNO = re.compile(r"(\\q?quad|\\hfill|~|\\,|\\;)*\s*\(\s*[A-Z]?\d+[a-z]?\s*\)\s*$")
NORM = [(r"\{\\bf\s*([^{}]*?)\}", r"\\mathbf{\1}"), (r"\{\\cal\s*([^{}]*?)\}", r"\\mathcal{\1}"),
        (r"\{\\rm\s*([^{}]*?)\}", r"\1"), (r"\{\\it\s*([^{}]*?)\}", r"\1"), (r"\{\\mathrm\{([^{}]*)\}\}", r"\1"),
        (r"\\mathbf\{\\(mu|epsilon|alpha|beta|sigma|theta)\}", r"\\boldsymbol{\\\1}"),
        (r"\\operatorname\*?\{([a-zA-Z ]+)\}", lambda m: m.group(1).replace(" ", "")),
        (r"\\(?:big|Big|bigg|Bigg)[lr]?", ""), (r"\\parallel", r"‖"), (r"\\\|", "‖"),
        (r"\\(?:q?quad)", ""), (r"\\stackrel", ""), (r"\^\{\}|_\{\}", ""),
        (r"\\mathrel\{\\mathop:\}=|\\coloneqq|\\mathrel\{:\}=", ":="),
        (r"\\mathbf\{\\([a-zA-Z]+)\}", r"\\boldsymbol{\\\1}"), (r"\\bm\{", r"\\boldsymbol{"),
        (r"\\textstyle|\\scriptstyle|\\displaystyle", ""), (r"\\(?:dfrac|tfrac)", r"\\frac"),
        (r"\{\}&|&\{\}", "&"), (r"\\(?:mathrm|operatorname)\{([a-zA-Z ]+)\}", lambda m: m.group(1).replace(" ", ""))]


def strip_eqno(tex: str) -> str:
    tex = re.sub(r"\\tag\*?\{[^}]*\}", "", tex or "").strip()
    return EQNO.sub("", tex).strip().rstrip(",.").strip()


def tokens(tex: str) -> list[str]:
    t = strip_eqno(tex)
    for a, b in NORM:
        t = re.sub(a, b, t)
    return tex_tokens(t)


def agree(a: str | None, b: str | None) -> bool:
    return bool(a and b) and tokens(a) == tokens(b)


# ------------------------------------------------------------------ OCR runner with crop-hash cache
def ocr(model: str, crops: dict[str, bytes]) -> dict[str, dict]:
    """{crop_id: png} → {crop_id: {"latex"} | {"error"}} for one local model (cached by crop sha)."""
    cdir = CACHE / "formula" / model
    cdir.mkdir(parents=True, exist_ok=True)
    out, todo = {}, []
    for cid, png in crops.items():
        h = sha256_bytes(png)
        p = cdir / f"{h}.json"
        if p.exists():
            out[cid] = json.loads(p.read_text())
        else:
            (cdir / f"{h}.png").write_bytes(png)
            todo.append({"id": cid, "image": str(cdir / f"{h}.png"), "sha": h})
    if todo:
        man, res_p = cdir / "batch.json", cdir / "batch.out.json"
        man.write_text(json.dumps(todo))
        from . import runtime
        runtime.ensure_pix2tex() if model == "pix2tex" else runtime.ensure_formula()
        p = runtime.run_worker("formula_ocr.py", [model, str(man), str(res_p)], timeout=3600)
        if p.returncode or not res_p.exists():
            raise RuntimeError(f"{model} formula OCR failed: {p.stderr[-400:]}")
        j = json.loads(res_p.read_text())
        for it in todo:
            r = dict(j["results"].get(it["id"], {"error": "no result"}), model=NAMES[model],
                     environment=j["environment"])
            (cdir / f"{it['sha']}.json").write_text(json.dumps(r))
            (cdir / f"{it['sha']}.png").unlink(missing_ok=True)
            out[it["id"]] = r
    return out


def parses(texs: list[str]) -> list[bool]:
    res = katex_check([{"tex": strip_eqno(t or "x"), "display": True} for t in texs])
    return [bool(t) and r["ok"] for t, r in zip(texs, res)]


def protocol(crops: dict[str, bytes]) -> dict[str, dict]:
    """Run the A/B/L protocol on equation crops. Returns per crop:
    {status, tex, needs_final_check, candidates: {model: tex|error}}."""
    if not crops:
        return {}
    A, B = ocr("pp-m", crops), ocr("pix2tex", crops)
    ids = list(crops)
    okA = dict(zip(ids, parses([A[i].get("latex") for i in ids])))
    okB = dict(zip(ids, parses([B[i].get("latex") for i in ids])))
    out, esc = {}, {}
    for i in ids:
        a, b = A[i].get("latex"), B[i].get("latex")
        cand = {"PP-FormulaNet_plus-M": a or A[i].get("error"), "pix2tex": b or B[i].get("error")}
        if okA[i] and okB[i] and agree(a, b):
            out[i] = {"status": "agree (M = pix2tex)", "tex": strip_eqno(a), "needs_final_check": False,
                      "candidates": cand}
        else:
            out[i] = {"candidates": cand}
            esc[i] = crops[i]
    if esc:
        L = ocr("pp-l", esc)
        okL = dict(zip(list(esc), parses([L[i].get("latex") for i in esc])))
        for i in esc:
            a, b, l = A[i].get("latex"), B[i].get("latex"), L[i].get("latex")
            out[i]["candidates"]["PP-FormulaNet_plus-L"] = l or L[i].get("error")
            if okL[i] and okA[i] and agree(l, a):
                out[i].update(status="escalated: L agrees with M", tex=strip_eqno(a), needs_final_check=False)
            elif okL[i] and okB[i] and agree(l, b):
                out[i].update(status="escalated: L agrees with pix2tex", tex=strip_eqno(b), needs_final_check=False)
            else:
                out[i].update(status="needs_final_check: L proposed a third reading", tex=None,
                              needs_final_check=True)
    return out


# ------------------------------------------------------------------ PDF: crops from Docling formula boxes
def pdf_crops(pdf_bytes: bytes, layout: dict, max_page: int | None = None, dpi: int = 300) -> dict[str, dict]:
    """{crop_id: {page, rect, png, sha256, eqno}} for every display-formula box. A printed equation
    number at the right edge of the box is cut off the crop and kept separately."""
    import fitz
    pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    out = {}
    for k, f in enumerate(layout.get("formulas", [])):
        for j, bx in enumerate(f["boxes"]):
            if max_page and bx["page"] > max_page:
                continue
            page = pdf.load_page(bx["page"] - 1)
            r = fitz.Rect(bx["l"], bx["t"], bx["r"], bx["b"])
            if r.width < 8 or r.height < 6:
                continue
            eqno = None
            for w in page.get_text("words", clip=r):
                if re.fullmatch(r"\(\s*[A-Z]?\d+[a-z]?\s*\)", w[4]) and w[0] > r.x0 + 0.7 * r.width:
                    eqno = w[4].strip("()")
                    r.x1 = min(r.x1, w[0] - 1)
            r = (r + (-2, -2, 2, 2)) & page.rect
            png = page.get_pixmap(dpi=dpi, clip=r).tobytes("png")
            out[f"p{bx['page']}-f{k}-{j}"] = {"page": bx["page"], "rect": [round(v, 2) for v in r], "png": png,
                                              "sha256": sha256_bytes(png), "eqno": eqno}
    return out
