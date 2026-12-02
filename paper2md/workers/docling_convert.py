"""Structured read of a non-PDF document (DOCX, PPTX, XLSX, ODT, RTF, EPUB, LaTeX, Markdown, ...).

    <model env python> docling_convert.py in.file out_dir

Writes out_dir/doc.md and out_dir/pictures.json. The Markdown follows the transcription conventions
of the PDF route, so the same block parser reads it: display math in $$, tables as pipe tables,
each picture as a line "<<FIGURE label>>" followed by its caption (or "<<FIGURE>>" when it has
none), saved as out_dir/picture-N.png. These readers parse the file's own structure; no OCR.
"""
import json
import re
import sys
import time
from importlib.metadata import version
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter
from docling_core.types.doc import ImageRefMode, PictureItem

LABEL = re.compile(r"^\s*((?:Supplementary |Extended Data )?(?:Figure|Fig\.?)\s*S?\d+[A-Za-z]?)", re.I)
MARK = "PAPER2MDPICTURE"


def main(src, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    conv = DocumentConverter(allowed_formats=[f for f in InputFormat if f != InputFormat.PDF])
    res = conv.convert(src, raises_on_error=True)
    doc = res.document
    pics = []
    for i, p in enumerate(doc.pictures):
        cap = (p.caption_text(doc) or "").strip()
        m = LABEL.match(cap)
        f = None
        img = p.get_image(doc)
        if img is not None:
            f = f"picture-{i + 1}.png"
            img.save(out / f)
        pics.append({"index": i, "file": f, "caption": cap, "label": m.group(1) if m else ""})
    md = doc.export_to_markdown(image_mode=ImageRefMode.PLACEHOLDER, image_placeholder=MARK)
    # Rebuild in order: replace each placeholder with the figure marker + caption, dropping the
    # caption paragraph Docling also emits next to the picture.
    md_out, n = [], 0
    caps = {p["caption"] for p in pics if p["caption"]}
    for chunk in re.split(r"\n\s*\n", md):
        c = chunk.strip()
        if c in caps:
            continue
        while MARK in c:
            before, c = c.split(MARK, 1)
            if before.strip():
                md_out.append(before.strip())
            p = pics[n] if n < len(pics) else {"label": "", "caption": ""}
            n += 1
            md_out.append(f"<<FIGURE {p['label']}>> {p['caption']}".strip() if p["caption"] else "<<FIGURE>>")
            c = c.strip()
        if c:
            md_out.append(c)
    (out / "doc.md").write_text("\n\n".join(md_out) + "\n", encoding="utf-8")
    (out / "pictures.json").write_text(json.dumps({
        "docling_version": version("docling"), "format": res.input.format.value,
        "seconds": round(time.monotonic() - t0, 1), "title": doc.name, "pictures": pics,
        "placeholders_used": n}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
