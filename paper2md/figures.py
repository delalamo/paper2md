"""PDF figure location and cropping, as a standalone, benchmarkable component.

    locate_figures(pdf_bytes, strategy="docling") -> [Region]   # PDF in, labelled regions out
    render_region(pdf_bytes, region, dpi) -> png bytes          # pixels from the original PDF
    attach_figures(doc, pdf_bytes, assets_dir, key)              # pipeline glue for the PDF route

A strategy proposes candidate artwork boxes; everything after that (grouping per caption,
splitting at interior captions, edge-prose exclusion, white trimming, contamination flags) is
shared, so strategies can be compared on the benchmark (bench/) under identical rules.
No model ever draws or edits artwork; a model may only flag a crop for review.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import fitz

from . import llm
from .util import CACHE, sha256_bytes
LABEL_RE = re.compile(r"^\s*(?:\*\*)?((?:Supplementary |Extended Data |Supporting )?(?:Figure|Fig\.?)\s*S?\d+[A-Za-z]?)\b", re.I)
# A caption *starts* with the label followed by punctuation ("Figure 3:", "Fig. 3 |", "Figure 3."),
# which separates captions from body sentences such as "Figure 3 shows ...".
CAPTION_START_RE = re.compile(LABEL_RE.pattern + r"\s*[:.|–—]", re.I)
PAD = 4.0
DPI = 300


@dataclass
class Region:
    label: str                       # normalised, e.g. "figure 3"
    printed_label: str               # as printed, e.g. "Fig. 3"
    page: int                        # 1-based
    rect: list                       # [x0, y0, x1, y1] PDF points, top-left origin
    caption_box: list
    caption_text: str
    parts: int
    strategy: str
    flags: list = field(default_factory=list)
    part: int = 1
    parts_total: int = 1
    caption_page: int | None = None  # set when the caption is printed on another page


def norm_label(s: str) -> str:
    m = LABEL_RE.match(s or "")
    if not m:
        return ""
    lab = re.sub(r"\bFig(?:ure)?\.?\s*", "Figure ", m.group(1), flags=re.I)
    return re.sub(r"\s+", " ", lab).strip().lower()


def prose_words(t: str) -> int:
    """Alphabetic words of 3+ letters: high for captions/body text, low for axis/tick/panel labels."""
    return len(re.findall(r"[A-Za-z]{3,}", t))


# ------------------------------------------------------------------ layout providers
def docling_layout(pdf_bytes: bytes) -> dict:
    h = sha256_bytes(pdf_bytes)
    out = CACHE / "docling" / f"{h}.layout.json"
    if out.exists():
        cached = json.loads(out.read_text())
        if cached.get("schema", 1) >= 2:          # schema 2 adds formula boxes
            return cached
    out.parent.mkdir(parents=True, exist_ok=True)
    src = out.with_suffix(".pdf")
    src.write_bytes(pdf_bytes)
    from . import runtime
    p = runtime.run_worker("docling_layout.py", [str(src), str(out)], timeout=1800)
    src.unlink(missing_ok=True)
    if p.returncode or not out.exists():
        raise RuntimeError("docling layout failed: " + p.stderr[-600:])
    return json.loads(out.read_text())


BOLD_FONT = re.compile(r"bold|black|heavy|semibold|demi|medi", re.I)


def _blocks_with_style(page: fitz.Page):
    """Text blocks + whether their first span is set apart from body text: bold (flag or font name),
    a different font from the page's dominant body font (obfuscated font names), or a smaller size."""
    blocks, chars_by_font, chars_by_size = [], {}, {}
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        spans = [sp for ln in b["lines"] for sp in ln["spans"] if sp["text"].strip()]
        if not spans:
            continue
        for sp in spans:
            chars_by_font[sp["font"]] = chars_by_font.get(sp["font"], 0) + len(sp["text"])
            sz = round(sp["size"], 1)
            chars_by_size[sz] = chars_by_size.get(sz, 0) + len(sp["text"])
        blocks.append((b, spans))
    body_font = max(chars_by_font, key=chars_by_font.get) if chars_by_font else None
    body_size = max(chars_by_size, key=chars_by_size.get) if chars_by_size else None
    for b, spans in blocks:
        text = " ".join(" ".join(sp["text"] for sp in spans).split())
        f0 = spans[0]
        distinct = bool(f0["flags"] & 16) or bool(BOLD_FONT.search(f0["font"])) or f0["font"] != body_font \
            or (body_size and round(f0["size"], 1) < body_size - 0.4)
        yield fitz.Rect(b["bbox"]), text, distinct


def find_captions(pdf: fitz.Document, layout: dict) -> tuple[list[dict], list[dict]]:
    """Labelled captions from Docling plus caption-shaped text-layer blocks it missed.
    A caption starts with its label followed by punctuation ("Figure 3:", "Fig. 3 |") or with a bold
    label ("**Fig. 3** Joint identification…", Nature style); body sentences ("Figure 3 shows") don't."""
    caps, loose = [], []
    for c in layout["captions"]:
        lab = norm_label(c["text"])
        for bx in c["boxes"]:
            item = {"label": lab, "printed": LABEL_RE.match(c["text"]).group(1) if lab else "",
                    "page": bx["page"], "box": [bx["l"], bx["t"], bx["r"], bx["b"]], "text": c["text"],
                    "source": "docling"}
            (caps if lab else loose).append(item)
    have = {(c["label"], c["page"]) for c in caps}
    for pno in range(pdf.page_count):
        for rect, t, bold in _blocks_with_style(pdf.load_page(pno)):
            if not (CAPTION_START_RE.match(t) or (LABEL_RE.match(t) and bold)):
                continue
            lab = norm_label(t)
            if (lab, pno + 1) in have:
                continue
            caps.append({"label": lab, "printed": LABEL_RE.match(t).group(1), "page": pno + 1,
                         "box": list(rect), "text": t, "source": "text-layer"})
            have.add((lab, pno + 1))
    for c in caps:   # multi-page figures: "Figure 7. Cont." / "(continued)" marks a continuation part
        c["continuation"] = bool(re.match(LABEL_RE.pattern + r"\s*[.:|]?\s*\(?(cont(inued)?\.?|continued)\)?", c["text"], re.I))
    return caps, loose


def prose_rects(pdf: fitz.Document, caps: list[dict]) -> dict[int, list[fitz.Rect]]:
    """Body-text blocks per page (barriers a figure region never crosses); captions excluded."""
    out = {}
    capr = {(c["page"], tuple(round(v) for v in c["box"])) for c in caps}
    for pno in range(pdf.page_count):
        rs = []
        for x0, y0, x1, y1, txt, *_ in pdf.load_page(pno).get_text("blocks"):
            if prose_words(txt) >= 8 and not LABEL_RE.match(" ".join(txt.split())) \
                    and (pno + 1, (round(x0), round(y0), round(x1), round(y1))) not in capr:
                rs.append(fitz.Rect(x0, y0, x1, y1))
        out[pno + 1] = rs
    return out


# ------------------------------------------------------------------ candidate artwork boxes (strategies)
def _furniture(boxes: list[dict], pages: dict) -> set:
    """Logos/headers: boxes repeated at the same place on ≥3 pages, or small boxes in the header/footer band."""
    key = lambda b: (round(b["l"] / 2), round(b["t"] / 2), round(b["r"] / 2), round(b["b"] / 2))
    counts = {}
    for b in boxes:
        counts[key(b)] = counts.get(key(b), 0) + 1
    bad = set()
    for i, b in enumerate(boxes):
        w, h = pages[str(b["page"])]
        small = (b["r"] - b["l"]) * (b["b"] - b["t"]) < 0.08 * w * h
        band = b["b"] < 0.08 * h or b["t"] > 0.92 * h
        # repetition marks furniture only for logo-sized objects: identical full-page figure
        # layouts (appendix sample grids) repeat too and must survive
        if (counts[key(b)] >= 3 and small) or (small and band):
            bad.add(i)
    return bad


def boxes_docling(pdf, layout, caps, prose) -> list[dict]:
    boxes = [{"page": bx["page"], "l": bx["l"], "t": bx["t"], "r": bx["r"], "b": bx["b"], "src": "docling"}
             for p in layout["pictures"] for bx in p["boxes"]]
    bad = _furniture(boxes, layout["pages"])
    return [b for i, b in enumerate(boxes) if i not in bad]


def _content_union(page: fitz.Page, region: fitz.Rect, furniture: list[fitz.Rect]):
    """Union of images, vector drawings and short text labels inside a region (page furniture excluded)."""
    rs = [fitz.Rect(i["bbox"]) for i in page.get_image_info() if fitz.Rect(i["bbox"]).intersects(region)]
    for d in page.get_drawings():
        r = fitz.Rect(d["rect"])
        if r.intersects(region) and not (r.height < 1.5 and r.width > 0.6 * region.width) \
                and abs(r) < 0.95 * abs(page.rect):
            rs.append(r)
    for rect, t, _ in _blocks_with_style(page):
        if rect.intersects(region) and prose_words(t) < 8 and not LABEL_RE.match(t):
            rs.append(rect)
    rs = [r & region for r in rs if not (r & region).is_empty and not any(abs(r & f) > 0.5 * abs(r) for f in furniture if abs(r))]
    if not rs:
        return None
    u = fitz.Rect(rs[0])
    for r in rs[1:]:
        u |= r
    return u


def page_furniture(pdf: fitz.Document) -> dict[int, list[fitz.Rect]]:
    """Running heads/footers, logos, rules, side stamps: objects recurring at the same place on many pages."""
    seen, per_page = {}, {}
    for pno in range(pdf.page_count):
        page = pdf.load_page(pno)
        objs = []
        for x0, y0, x1, y1, txt, *_ in page.get_text("blocks"):
            objs.append((("t", round(y0 / 4), re.sub(r"\d+", "#", " ".join(txt.split()))[:40]), fitz.Rect(x0, y0, x1, y1)))
        for im in page.get_image_info():
            r = fitz.Rect(im["bbox"])
            objs.append((("i", round(r.x0 / 4), round(r.y0 / 4), round(r.width / 4), round(r.height / 4)), r))
        for d in page.get_drawings():
            r = fitz.Rect(d["rect"])
            if r.height < 3 or r.width < 3:            # rules and thin bars only (cheap, typical furniture)
                objs.append((("d", round(r.x0 / 4), round(r.y0 / 4), round(r.width / 4)), r))
        per_page[pno + 1] = objs
        for k, _ in objs:
            seen.setdefault(k, set()).add(pno)
    need = max(3, int(0.3 * pdf.page_count)) if pdf.page_count >= 4 else 99
    area = abs(pdf.load_page(0).rect) if pdf.page_count else 1
    return {p: [r for k, r in objs if len(seen[k]) >= need and abs(r) < 0.08 * area] for p, objs in per_page.items()}


def boxes_geometric(pdf, layout, caps, prose) -> list[dict]:
    """Figure = space between its caption and the nearest body text (or another caption) in the
    caption's columns, tightened to drawn content. Independent of any layout model."""
    out = []
    furniture = page_furniture(pdf)
    for c in caps:
        page = pdf.load_page(c["page"] - 1)
        W, H = page.rect.width, page.rect.height
        cap = fitz.Rect(c["box"])
        others = [fitz.Rect(o["box"]) for o in caps if o["page"] == c["page"] and o is not c]
        furn = furniture.get(c["page"], [])
        obstacles = prose.get(c["page"], []) + others + furn

        def region_for(x0, x1):
            bars = [r for r in obstacles if min(r.x1, x1) - max(r.x0, x0) > 0.3 * min(r.width, x1 - x0)]
            top = max([r.y1 for r in bars if r.y1 <= cap.y0 + 2] + [0.05 * H])
            reg = fitz.Rect(x0, top + 1, x1, cap.y0 - 1)
            if reg.height < 40:                     # caption printed above its figure
                bottom = min([r.y0 for r in bars if r.y0 >= cap.y1 - 2] + [0.95 * H])
                reg = fitz.Rect(x0, cap.y1 + 1, x1, bottom - 1)
            return reg
        # The caption's own width understates figures with two-column or short centred captions:
        # widen to the full text block when no body text sits beside the figure in that band.
        narrow = region_for(cap.x0, cap.x1)
        wide = region_for(0.06 * W, 0.94 * W)
        beside = any(min(o.y1, cap.y1) - max(o.y0, cap.y0) > 0 for o in others)   # side-by-side figures
        region = wide if (wide.height >= 0.9 * narrow.height and not beside) else narrow
        if region.height < 20:
            continue
        u = _content_union(page, region, furn)
        if u and u.height > 15 and u.width > 15:
            out.append({"page": c["page"], "l": u.x0, "t": u.y0, "r": u.x1, "b": u.y1, "src": "geometric",
                        "label": c["label"], "capkey": _capkey(c)})
    return out


def boxes_hybrid(pdf, layout, caps, prose) -> list[dict]:
    """Geometric regions, plus Docling pictures for captions geometry could not resolve."""
    return boxes_geometric(pdf, layout, caps, prose) + \
        [dict(b, only_for_missing=True) for b in boxes_docling(pdf, layout, caps, prose)]


STRATEGIES = {"docling": boxes_docling, "geometric": boxes_geometric, "hybrid": boxes_hybrid}


# ------------------------------------------------------------------ shared region rules
def _hoverlap(a, b) -> float:
    return max(0.0, min(a["r"], b["r"]) - max(a["l"], b["l"])) / max(1.0, min(a["r"] - a["l"], b["r"] - b["l"]))


def _capkey(c) -> tuple:
    return (c["label"], c["page"], round(c["box"][1]))


def _box(c):
    l, t, r, b = c["box"]
    return {"page": c["page"], "l": l, "t": t, "r": r, "b": b}


def _crosses_prose(it: dict, cap: dict, prose: list[fitz.Rect]) -> bool:
    """True if body text lies between an artwork part and its caption (the part belongs elsewhere)."""
    lo, hi = (it["b"], cap["t"]) if it["b"] <= cap["t"] + 6 else (cap["b"], it["t"])
    for r in prose:
        if r.y0 >= lo - 1 and r.y1 <= hi + 1 and min(r.x1, it["r"]) - max(r.x0, it["l"]) > 0.3 * min(r.width, it["r"] - it["l"]):
            return True
    return False


def group(boxes: list[dict], caps: list[dict], loose: list[dict], prose: dict) -> dict:
    """Assign each artwork box (and unlabelled sub-caption) to the nearest labelled caption below it
    on the same page; split boxes that swallow a caption; never merge across body text.
    Returns label → (caption, [parts])."""
    capb = [dict(_box(c), cap=c) for c in caps]
    bykey = {_capkey(c["cap"]): c for c in capb}
    out: dict = {}
    labelled = {b["capkey"] for b in boxes if b.get("capkey")}
    items = []
    for bx in boxes:
        if bx.get("capkey"):
            out.setdefault(bx["capkey"], (bykey[bx["capkey"]]["cap"], []))[1].append(dict(bx, kind="art"))
            continue
        pieces = [dict(bx, kind="art")]
        for c in sorted((c for c in capb if c["page"] == bx["page"] and _hoverlap(bx, c) > 0.3
                         and bx["t"] + 10 < c["t"] and c["b"] < bx["b"] - 10), key=lambda c: c["t"]):
            last = pieces.pop()
            pieces += [dict(last, b=c["t"] - 1), dict(last, t=c["b"] + 1)]
        items += [pc for pc in pieces if pc["b"] - pc["t"] > 15]
    items += [dict(_box(c), kind="subcaption") for c in loose]
    for it in items:
        same = [c for c in capb if c["page"] == it["page"] and _hoverlap(it, c) > 0.3]
        below = [c for c in same if c["t"] >= it["b"] - 6 or (it["t"] + 0.3 * (it["b"] - it["t"]) < c["t"] < it["b"])]
        above = [c for c in same if c["b"] <= it["t"] + 6]
        cap = min(below, key=lambda c: c["t"] - it["b"]) if below else \
            (min(above, key=lambda c: it["t"] - c["b"]) if above and it["kind"] == "art" else None)
        if not cap or _crosses_prose(it, cap, prose.get(it["page"], [])):
            continue
        key = _capkey(cap["cap"])
        if it.get("only_for_missing") and key in labelled:
            continue
        out.setdefault(key, (cap["cap"], []))[1].append(it)
    return {k: v for k, v in out.items() if any(i["kind"] == "art" for i in v[1])}


def exclude_edge_text(page: fitz.Page, rect: fitz.Rect) -> fitz.Rect:
    """Move crop edges past caption/prose lines that intrude at the top or bottom of the region."""
    r = fitz.Rect(rect)
    for _ in range(3):
        moved = False
        for x0, y0, x1, y1, txt, *_ in page.get_text("blocks", clip=r):
            b = fitz.Rect(x0, y0, x1, y1)
            if (b & r).is_empty or prose_words(txt) < 8:
                continue
            if b.y0 <= r.y0 + 0.25 * r.height and b.y1 < r.y1:
                r.y0, moved = b.y1 + 1, True
            elif b.y1 >= r.y1 - 0.25 * r.height and b.y0 > r.y0:
                r.y1, moved = b.y0 - 1, True
        if not moved:
            break
    return r if r.height > 20 else rect


def trim_white(page: fitz.Page, rect: fitz.Rect, keep: float = 3.0) -> fitz.Rect:
    """Shrink a crop to its non-white content. Thin lines spanning most of an edge (publisher
    frames, rules) are ignored, so a framed figure trims to its artwork."""
    pm = page.get_pixmap(clip=rect, dpi=72, alpha=False, colorspace=fitz.csGRAY)
    w, h = pm.width, pm.height
    if not w or not h:
        return rect
    import numpy as np
    a = np.frombuffer(pm.samples, dtype=np.uint8).reshape(h, pm.stride)[:, :w] < 245
    a = a.copy()
    for _ in range(2):                       # strip border frames (≤3 px thick, ≥80% long)
        rows = a.mean(axis=1) > 0.8
        cols = a.mean(axis=0) > 0.8
        for idx in np.where(rows)[0]:
            if idx < 6 or idx > h - 7:
                a[max(0, idx - 1):idx + 2, :] = False
        for idx in np.where(cols)[0]:
            if idx < 6 or idx > w - 7:
                a[:, max(0, idx - 1):idx + 2] = False
    ys, xs = np.where(a)
    if not len(ys):
        return rect
    sx, sy = rect.width / w, rect.height / h
    return fitz.Rect(rect.x0 + max(0, xs.min() - 1) * sx - keep, rect.y0 + max(0, ys.min() - 1) * sy - keep,
                     rect.x0 + (xs.max() + 2) * sx + keep, rect.y0 + (ys.max() + 2) * sy + keep) & rect


def avoid_furniture(rect: fitz.Rect, furniture: list[fitz.Rect]) -> fitz.Rect:
    """Pull crop edges off running heads/footers, logos and side stamps that intrude at an edge."""
    r = fitz.Rect(rect)
    for f in furniture:
        i = f & r
        if i.is_empty or abs(i) < 0.3 * abs(f):
            continue
        if f.y1 <= r.y0 + 0.3 * r.height:
            r.y0 = max(r.y0, f.y1 + 1)
        elif f.y0 >= r.y1 - 0.3 * r.height:
            r.y1 = min(r.y1, f.y0 - 1)
        elif f.x1 <= r.x0 + 0.2 * r.width:
            r.x0 = max(r.x0, f.x1 + 1)
        elif f.x0 >= r.x1 - 0.2 * r.width:
            r.x1 = min(r.x1, f.x0 - 1)
    return r if r.height > 15 and r.width > 15 else rect


def text_contamination(page: fitz.Page, rect: fitz.Rect) -> list[str]:
    """Caption labels or running prose from the PDF text layer that fall inside a crop."""
    bad = []
    for x0, y0, x1, y1, txt, *_ in page.get_text("blocks", clip=rect):
        inside = fitz.Rect(x0, y0, x1, y1) & rect
        if inside.is_empty or abs(inside) < 0.2 * abs(fitz.Rect(x0, y0, x1, y1)):
            continue
        t = " ".join(txt.split())
        if norm_label(t) or prose_words(t) >= 10:
            bad.append(t[:120])
    return bad


def locate_figures(pdf_bytes: bytes, strategy: str = "docling") -> list[Region]:
    layout = docling_layout(pdf_bytes)
    pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    caps, loose = find_captions(pdf, layout)
    prose = prose_rects(pdf, caps)
    furniture = page_furniture(pdf)
    groups = group(STRATEGIES[strategy](pdf, layout, caps, prose), caps, loose, prose)
    regions = []
    for key, (cap, parts) in groups.items():
        lab = cap["label"]
        page = pdf.load_page(cap["page"] - 1)
        art = [p for p in parts]
        l, t = min(p["l"] for p in art), min(p["t"] for p in art)
        r, b = max(p["r"] for p in art), max(p["b"] for p in art)
        rect = fitz.Rect(l - PAD, t - PAD, r + PAD, b + PAD) & page.rect
        ct = cap["box"][1]
        if rect.y0 < ct < rect.y1 + PAD:                 # never reach into the figure's own caption below
            rect.y1 = min(rect.y1, ct - 1)
        rect = avoid_furniture(rect, furniture.get(cap["page"], []))
        rect = trim_white(page, exclude_edge_text(page, rect))
        flags = [f"text inside crop: {x[:80]}" for x in text_contamination(page, rect)]
        if cap["source"] == "text-layer":
            flags.append("caption located from text layer (layout model missed it)")
        regions.append(Region(lab, cap["printed"], cap["page"], [round(v, 2) for v in rect], cap["box"],
                              cap["text"], len(art), strategy, flags))
    for c in caps:
        if _capkey(c) not in groups and not c.get("continuation"):
            regions.append(Region(c["label"], c["printed"], c["page"], [], c["box"], c["text"], 0, strategy,
                                  ["caption found but no artwork region"]))
    regions = place_orphans(pdf, layout, regions, prose, furniture, strategy)
    regions = sorted(regions, key=lambda r: (r.page, r.caption_box[1] if r.caption_box else 0))
    seen: dict = {}
    for r in regions:                       # parts of multi-page figures, in reading order
        seen[r.label] = seen.get(r.label, 0) + 1
        r.part = seen[r.label]
    for r in regions:
        r.parts_total = seen[r.label]
        if r.parts_total > 1:
            r.flags.append(f"multi-part figure: part {r.part} of {r.parts_total}")
    return regions


def _finish(page, rect, furniture) -> fitz.Rect:
    rect = avoid_furniture(fitz.Rect(rect) & page.rect, furniture)
    return trim_white(page, exclude_edge_text(page, rect))


def orphan_artwork(pdf, layout, regions, prose) -> dict[int, list[fitz.Rect]]:
    """Docling picture boxes no caption claimed: large enough to be scientific artwork, not page
    furniture, merged with neighbours on the same page when no body text lies between them."""
    boxes = [{"page": bx["page"], "l": bx["l"], "t": bx["t"], "r": bx["r"], "b": bx["b"]}
             for p in layout["pictures"] for bx in p["boxes"]]
    bad = _furniture(boxes, layout["pages"])
    out: dict[int, list[fitz.Rect]] = {}
    for i, b in enumerate(boxes):
        if i in bad:
            continue
        W, H = layout["pages"][str(b["page"])]
        r = fitz.Rect(b["l"], b["t"], b["r"], b["b"])
        if r.width < 0.2 * W or r.height < 0.08 * H or abs(r) < 0.04 * W * H:
            continue
        if any(x.rect and x.page == b["page"] and abs(fitz.Rect(x.rect) & r) > 0.3 * abs(r) for x in regions):
            continue
        out.setdefault(b["page"], []).append(r)
    for pg, rs in out.items():               # merge neighbouring boxes of one multi-panel artwork
        merged = True
        while merged:
            merged = False
            for a in range(len(rs)):
                for c in range(a + 1, len(rs)):
                    gap = fitz.Rect(rs[a]) | rs[c]
                    if (rs[a] + (-15, -15, 15, 15)).intersects(rs[c]) and \
                            not any(gap.contains(p) for p in prose.get(pg, [])):
                        rs[a] = gap
                        rs.pop(c)
                        merged = True
                        break
                if merged:
                    break
    return out


def place_orphans(pdf, layout, regions, prose, furniture, strategy) -> list:
    """Cross-page and captionless artwork (a caption may be on another page; a
    scientific figure may have no caption — never invent one). Every such region is flagged."""
    orphans = orphan_artwork(pdf, layout, regions, prose)

    def take(pg, pick):
        rs = orphans.get(pg, [])
        if pick in rs:
            rs.remove(pick)
    # 1. caption with no artwork on its page → the artwork on the facing page (previous first)
    for r in regions:
        if r.rect or not r.caption_box:
            continue
        for pg in (r.page - 1, r.page + 1):
            cands = orphans.get(pg, [])
            if not cands:
                continue
            art = max(cands, key=abs)
            page = pdf.load_page(pg - 1)
            rect = _finish(page, art, furniture.get(pg, []))
            take(pg, art)
            r.caption_page, r.page, r.rect = r.page, pg, [round(v, 2) for v in rect]
            r.flags = [f for f in r.flags if f != "caption found but no artwork region"]
            r.flags.append(f"caption printed on page {r.caption_page}, artwork on page {pg} (matched by position)")
            r.parts = 1
            break
    # 2. figure continued from the bottom of the previous page (no "Cont." label printed)
    for r in list(regions):
        if not r.rect or r.caption_page:
            continue
        H = pdf.load_page(r.page - 1).rect.height
        above = [p for p in prose.get(r.page, []) if p.y1 <= r.rect[1]]
        if r.rect[1] > 0.2 * H or above:
            continue
        prev = r.page - 1
        for art in sorted(orphans.get(prev, []), key=lambda a: -a.y1):
            Hp = pdf.load_page(prev - 1).rect.height
            below = [p for p in prose.get(prev, []) if p.y0 >= art.y1]
            if art.y1 > 0.6 * Hp and not below:
                rect = _finish(pdf.load_page(prev - 1), art, furniture.get(prev, []))
                take(prev, art)
                regions.append(Region(r.label, r.printed_label, prev, [round(v, 2) for v in rect], r.caption_box,
                                      r.caption_text, 1, strategy,
                                      [f"continues onto page {r.page} (no continuation label printed)"],
                                      caption_page=r.page))
                break
    # 3. remaining artwork has no caption: unlabelled, never given an invented caption
    for pg, rs in sorted(orphans.items()):
        for k, art in enumerate(sorted(rs, key=lambda a: (a.y0, a.x0)), 1):
            rect = _finish(pdf.load_page(pg - 1), art, furniture.get(pg, []))
            if rect.width < 30 or rect.height < 30:
                continue
            regions.append(Region(f"unlabelled p{pg}-{k}", "", pg, [round(v, 2) for v in rect], [], "", 1, strategy,
                                  ["no caption found: unlabelled artwork (review; no caption invented)"]))
    return regions


def render_region(pdf_bytes: bytes, region: Region, dpi: int = DPI) -> tuple[bytes, tuple]:
    pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    pix = pdf.load_page(region.page - 1).get_pixmap(clip=fitz.Rect(region.rect), dpi=dpi, alpha=False)
    return pix.tobytes("png"), (pix.width, pix.height)


# ------------------------------------------------------------------ optional model check (clipping only)
CHECK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["complete", "issue"],
                "properties": {"complete": {"type": "boolean"}, "issue": {"type": "string"}}}


def check_clipping(pdf_bytes: bytes, region: Region) -> dict:
    """Model judges only whether artwork is cut off; contamination is checked deterministically."""
    pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = pdf.load_page(region.page - 1)
    sh = page.new_shape()
    sh.draw_rect(fitz.Rect(region.rect))
    sh.finish(color=(1, 0, 0), width=2)
    sh.commit(overlay=True)
    res, out = llm.chat_json(llm.CHEAP_VISION, [{"role": "user", "content": [
        {"type": "text", "text": f"The red rectangle should enclose the complete artwork of {region.printed_label}: "
                                 "every panel, axis, tick label, legend, colour bar, panel letter and header row. "
                                 "The caption paragraph and body text are meant to be OUTSIDE the rectangle; that is correct. "
                                 "complete=false if any part of that figure's artwork lies outside the rectangle; "
                                 "issue = brief description (empty if none)."},
        llm.image_part(page.get_pixmap(dpi=110).tobytes("png"))]}], CHECK_SCHEMA, max_tokens=300,
        tag=f"figure-check {region.label}")
    res["cost"] = out.get("cost") or 0
    return res


# ------------------------------------------------------------------ PDF-route glue
AGREE_IOU = 0.9


def iou(a, b) -> float:
    i = fitz.Rect(a) & fitz.Rect(b)
    if i.is_empty:
        return 0.0
    return abs(i) / (abs(fitz.Rect(a)) + abs(fitz.Rect(b)) - abs(i))


def attach_figures(doc, pdf_bytes: bytes, assets_dir: Path, key: str, check: bool = True,
                   strategy: str = "docling", only_missing: bool = False) -> dict:
    """Crop figure artwork from the PDF. only_missing: patch a structured-source Doc, filling
    only figure blocks without artwork and adding no figures of its own."""
    all_regions = locate_figures(pdf_bytes, strategy)
    # Second, independent strategy: agreement is the auto-accept signal (bench: 70% accepted, 96.7% correct).
    other = "geometric" if strategy != "geometric" else "docling"
    second = {(r.label, r.page): r for r in locate_figures(pdf_bytes, other) if r.rect}
    for r in all_regions:
        o = second.get((r.label, r.page))
        if r.rect and (not o or iou(r.rect, o.rect) < AGREE_IOU):
            r.flags.append(f"strategies disagree ({strategy} vs {other}, IoU "
                           f"{iou(r.rect, o.rect) if o else 0:.2f})")
    regions, parts_by_label = {}, {}
    for r in all_regions:
        if r.rect:
            parts_by_label.setdefault(r.label, []).append(r)
        regions.setdefault(r.label, r)
    want = [b for b in doc.blocks if b["type"] == "figure" and not (only_missing and b.get("images"))]
    stats = {"figure_blocks": len(want), "regions": len(regions), "cropped": 0, "unmatched": [],
             "recovered_missing_figures": [], "check_flags": [], "check_cost": 0.0, "strategy": strategy}
    # A transcription may drop a label prefix ("Figure 3" for a printed "Supplementary Figure 3"):
    # when only the prefixed label exists in the PDF, the block takes the printed label.
    labels_now = {norm_label(b.get("label") or "") for b in want}
    for b in want:
        lab = norm_label(b.get("label") or "")
        if not lab or lab in regions:
            continue
        alts = [x for x in regions if x.endswith(" " + lab) and x not in labels_now]
        if len(alts) == 1:
            doc.change("figure label completed from the printed caption", b["label"], regions[alts[0]].printed_label,
                       b.get("loc"), evidence="only the prefixed label is printed in the PDF")
            b["label"] = regions[alts[0]].printed_label
            labels_now.add(alts[0])
    # figures the transcription skipped entirely: add them with the PDF caption text
    have = {norm_label(b.get("label") or "") for b in want}
    for lab, reg in regions.items():
        if only_missing or lab in have or not reg.rect:
            continue
        if lab.startswith("unlabelled"):       # artwork without a caption: navigation text only
            pos = max((k for k, b in enumerate(doc.blocks) if b.get("page", 0) <= reg.page), default=len(doc.blocks) - 1)
            doc.blocks.insert(pos + 1, {"type": "figure", "images": [], "label": "", "caption": "", "unlabelled": True,
                                        "region_label": lab, "page": reg.page,
                                        "nav": f"Unlabelled artwork, PDF page {reg.page}",
                                        "loc": {"kind": "pdf", "sha256": sha256_bytes(pdf_bytes), "pages": [reg.page]}})
            stats.setdefault("unlabelled_artwork", []).append(lab)
            continue
        body = re.sub(r"^\s*" + re.escape(reg.printed_label) + r"\s*[|:.–—]?\s*", "", reg.caption_text)
        num = lab.split()[-1]
        mention = re.compile(r"\b(?:Figs?\.|Figures?)\s*" + re.escape(num) + r"(?![0-9])")
        pos = next((k for k, b in enumerate(doc.blocks) if b["type"] == "para" and mention.search(b.get("text", ""))),
                   None)
        if pos is None:
            pos = max((k for k, b in enumerate(doc.blocks) if b.get("page", 0) <= reg.page), default=len(doc.blocks) - 1)
        doc.blocks.insert(pos + 1, {"type": "figure", "images": [], "label": reg.printed_label, "caption": body,
                                    "page": reg.page, "caption_source": "PDF text layer (missing from transcription)",
                                    "loc": {"kind": "pdf", "sha256": sha256_bytes(pdf_bytes), "pages": [reg.page],
                                            "caption_rect_pt_top_left": list(reg.caption_box) if reg.caption_box else None}})
        stats["recovered_missing_figures"].append(reg.printed_label)
        doc.notes.append(f"{reg.printed_label}: caption missing from transcription; recovered from PDF text layer "
                         "(first caption block only) — review")
    used = set()
    for b in doc.blocks:
        if b["type"] != "figure" or (only_missing and b.get("images")):
            continue
        lab = b.get("region_label") or norm_label(b.get("label") or "")
        reg = regions.get(lab)
        if not reg or not reg.rect or lab in used:
            stats["unmatched"].append(b.get("label") or "(no label)")
            continue
        used.add(lab)
        b["images"], b["artwork_parts"] = [], []
        for part in parts_by_label.get(lab, [reg]):
            png, size = render_region(pdf_bytes, part)
            sfx = f"-part{part.part}" if part.parts_total > 1 else ""
            name = f"{key}-{re.sub(r'[^0-9a-z]+', '-', lab).strip('-')}{sfx}.png"
            (assets_dir / name).write_bytes(png)
            b["images"].append(name)
            rec = {"source_sha256": sha256_bytes(pdf_bytes), "page": part.page, "rect_pt_top_left": part.rect,
                   "coordinates": "PDF points, origin top-left", "dpi": DPI, "parts_merged": part.parts,
                   "sha256": sha256_bytes(png), "size_px": list(size), "strategy": strategy, "flags": part.flags}
            b["artwork_parts"].append(rec)
            doc.assets.append({"file": name, **rec})
        b["artwork"] = b["artwork_parts"][-1]
        stats["cropped"] += 1
        if only_missing:
            doc.change("figure artwork cropped from the matching PDF", None, b["images"], b.get("loc"),
                       evidence=f"structured source had no artwork; {len(b['images'])} crop(s) from PDF p"
                                f"{reg.page}, flags: {reg.flags or 'none'}")
        flags = [f for f in reg.flags if not f.startswith("caption located")]
        if check:
            try:
                v = check_clipping(pdf_bytes, reg)
                stats["check_cost"] += v.pop("cost", 0)
                b["artwork"]["model_check"] = v
                if not v["complete"]:
                    flags.append("model: " + v["issue"][:100])
            except (ValueError, RuntimeError) as e:
                b["artwork"]["model_check"] = {"error": str(e)[:120]}
        if flags:
            stats["check_flags"].append({"label": b.get("label"), "issue": "; ".join(flags)})
    doc.notes = [n for n in doc.notes if "artwork not yet cropped" not in n]
    for u in stats["unmatched"]:
        doc.notes.append(f"{u}: no figure region located in the PDF; artwork not exported")
    for f in stats["check_flags"]:
        doc.notes.append(f"{f['label']}: crop flagged for review ({f['issue'][:120]})")
    stats["check_cost"] = round(stats["check_cost"], 4)
    return stats
