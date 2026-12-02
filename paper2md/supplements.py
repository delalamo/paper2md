"""Scientific supplements: discovery, acquisition and conversion.

Every discovered supplement gets exactly one disposition, recorded in doc.supplements:
  converted        PDF supplement converted by the PDF route and appended under its own heading,
                   with its own namespace for anchors, references and footnotes
  linked_data      data/archive/media file kept as a hashed attachment and listed, not converted
  administrative   peer-review file, reporting summary, editorial material: hashed, not converted
  unsupported      a format no converter reads, or conversion failed: blocks acceptance
  too_large        above the size cap; not downloaded
  unavailable      fetch failed
"""
from __future__ import annotations

import re
from pathlib import Path

import requests

from .util import UA, http_get, sha256_bytes, ws

MAX_BYTES = 60 * 1024 * 1024
ADMIN = re.compile(r"peer[\s-]*review|reporting summary|transparent|editorial|author checklist|"
                   r"nr-reporting|life sciences reporting", re.I)
# Stricter, for the first page of an unlabelled PDF (scientific text may say "transparent", "editorial").
ADMIN_FIRST = re.compile(r"peer review file|reviewers'? comments|reporting summary|transparent peer review|"
                         r"author checklist|editorial (?:policy )?checklist", re.I)
DATA_EXT = {"xlsx", "xls", "csv", "tsv", "txt", "zip", "gz", "tgz", "tar", "json", "pdb", "cif", "fasta",
            "fa", "mp4", "mov", "avi", "gif", "sdf", "mol2", "h5", "npz", "py", "ipynb", "r"}


def supp(label: str, url: str, caption: str = "", loc: dict | None = None, href: str = "") -> dict:
    return {"label": ws(label) or url.rsplit("/", 1)[-1], "caption": ws(caption), "url": url, "href": href,
            "loc": loc, "disposition": None}


def head_size(url: str) -> int | None:
    try:
        r = requests.head(url, headers={"User-Agent": UA}, allow_redirects=True, timeout=30)
        n = r.headers.get("content-length")
        return int(n) if n and r.status_code < 400 else None
    except requests.RequestException:
        return None


def kind_of(name: str, body: bytes) -> str:
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    if body[:4] == b"%PDF":
        return "pdf"
    if ext in ("docx", "doc", "odt", "rtf", "pptx", "ppt", "epub", "tex", "md", "markdown", "latex"):
        return "document"
    if ext in ("html", "htm", "xhtml") or body[:200].lstrip().lower().startswith((b"<!doctype html", b"<html")):
        return "html"
    if ext in ("xml", "nxml") and b"<article" in body[:4000]:
        return "jats"
    if ext in ("png", "jpg", "jpeg", "tif", "tiff"):
        return "image"
    if ext in DATA_EXT or body[:2] == b"PK":
        return "data"
    return ext or "unknown"


def ingest(doc, supps: list[dict], out_dir: Path, key: str, convert_file=None) -> list[dict]:
    """Acquire and dispose of every supplement. convert_file(path, ns, fmt) -> Doc for convertible
    supplements (PDF, document, HTML, JATS; a supplied image is read as a one-page PDF)."""
    sdir = out_dir / "supplements"
    sdir.mkdir(parents=True, exist_ok=True)
    seen = set()
    n = 0
    for s in supps:
        if s["url"] in seen:
            s["disposition"], s["reason"] = "duplicate", "same file listed twice"
            continue
        seen.add(s["url"])
        n += 1
        if not s["url"]:
            s["disposition"], s["reason"] = "unavailable", "file not in the open-access package"
            continue
        s["ns"] = f"supp{n}"
        what = f"{s['label']} {s['caption']}"
        size = head_size(s["url"])
        s["bytes"] = size
        if size and size > MAX_BYTES:
            s["disposition"], s["reason"] = "too_large", f"{size} bytes > cap {MAX_BYTES}"
            continue
        try:
            body, meta = http_get(s["url"], binary=True, ttl_days=365)
            if meta["status"] != 200:
                raise RuntimeError(f"HTTP {meta['status']}")
        except RuntimeError as e:
            s["disposition"], s["reason"] = "unavailable", str(e)[:150]
            continue
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", s["url"].rsplit("/", 1)[-1])
        path = sdir / name
        path.write_bytes(body)
        s.update(sha256=sha256_bytes(body), bytes=len(body), file=f"supplements/{name}", format=kind_of(name, body))
        doc.add_source_file("supplement", s["url"], s["sha256"], s["format"], label=s["label"], file=s["file"])
        first = ""
        if s["format"] == "pdf":            # the document's own first page names peer-review/reporting files
            try:
                import fitz
                first = fitz.open(stream=body, filetype="pdf").load_page(0).get_text()[:1500]
            except Exception:
                first = ""
        if ADMIN.search(what) or ADMIN_FIRST.search(first):
            s["disposition"], s["reason"] = "administrative", "peer review / reporting material" + (
                "" if ADMIN.search(what) else " (identified from its first page)")
        elif s["format"] in ("pdf", "document", "html", "jats") or (s["format"] == "image" and s.get("supplied")):
            if not convert_file:
                s["disposition"], s["reason"] = "unsupported", "no converter available"
                continue
            try:
                sub = convert_file(str(path.resolve()), s["ns"], s["format"])
                append_supplement(doc, sub, s)
                s["disposition"] = "converted"
            except Exception as e:          # keep the file and the reason; this blocks acceptance
                s["disposition"], s["reason"] = "unsupported", f"conversion failed: {type(e).__name__}: {e}"[:200]
        elif s["format"] == "data":
            s["disposition"], s["reason"] = "linked_data", "data/archive/media: kept as a hashed attachment"
        else:
            s["disposition"], s["reason"] = "unsupported", f"no converter installed for {s['format']}"
    return supps


def append_supplement(doc, sub, s: dict):
    """Append a converted supplement under its own heading; namespace its keys and anchors."""
    ns = s["ns"]
    doc.add("heading", level=2, text=f"Supplementary information: {s['label']}", ns=ns,
            loc={"kind": "supplement", "file": s.get("file"), "sha256": s.get("sha256")})
    if s.get("caption"):
        doc.add("para", text=s["caption"], ns=ns, loc={"kind": "supplement", "file": s.get("file")})

    def rekey(t):
        t = re.sub(r"⟦c:([^⟧]+)⟧", lambda m: "⟦c:" + "|".join(f"{ns}:{k}" for k in m.group(1).split("|")) + "⟧", t)
        return re.sub(r"\[\^(\w+)\]", lambda m: f"[^{ns}{m.group(1)}]", t)
    for b in sub.blocks:
        b = dict(b, ns=ns)
        for f in ("text", "caption", "md", "note"):
            if isinstance(b.get(f), str):
                b[f] = rekey(b[f])
        for f in ("items", "lines"):
            if b.get(f):
                b[f] = [rekey(x) for x in b[f]]
        if b["type"] == "heading":
            b["level"] = min(6, b["level"] + 1)
        doc.blocks.append(b)
    for k, r in sub.refs.items():
        r.key = f"{ns}:{k}"
        doc.refs[r.key] = r
    for k, v in sub.footnotes.items():
        doc.footnotes[f"{ns}{k}"] = rekey(v)
    doc.assets += sub.assets
    doc.changes += [dict(c, supplement=ns) for c in sub.changes]
    doc.excluded += [dict(e, supplement=ns) for e in sub.excluded]
    doc.cite_occurrences += [dict(c, supplement=ns, keys=[f"{ns}:{k}" for k in c["keys"]]) for c in sub.cite_occurrences]
    doc.notes += [f"[{s['label']}] {n}" for n in sub.notes]
    s["inventory"] = sub.inventory


def data_list_block(doc, supps: list[dict]):
    """List the non-converted supplements (data, administrative, unsupported) in the note."""
    items = []
    for s in supps:
        if s["disposition"] in ("linked_data", "administrative", "unsupported", "too_large", "unavailable"):
            link = f"[[{s['file'].rsplit('/', 1)[-1]}]]" if s.get("file") and s["disposition"] == "linked_data" else ""
            items.append(f"**{s['label']}**" + (f" — {s['caption']}" if s.get("caption") else "") +
                         (f" {link}" if link else "") + f" *({s['disposition'].replace('_', ' ')})*")
    if items:
        doc.add("heading", level=2, text="Supplementary files", loc={"kind": "supplement", "part": "list"})
        doc.add("list", ordered=False, items=items, loc={"kind": "supplement", "part": "list"})
