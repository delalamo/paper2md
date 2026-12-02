"""Any non-PDF, non-HTML document: DOCX, PPTX, ODT, RTF, EPUB, LaTeX, Markdown, plain text, ...

The file's own structure is read locally (Docling's format readers; no OCR and no API calls), written
in the PDF route's transcription conventions, and parsed by the same block parser, so bibliography
detection, citation linking and the renderer are identical across inputs. Embedded pictures keep
their original pixels; a picture without a printed caption stays unlabelled (no caption is invented).
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from ..model import Doc
from ..util import CACHE, sha256_bytes
from .pdf_vlm import PdfVlmConverter

TEXT_EXT = {".md", ".markdown", ".txt", ".text"}


class DocumentConverter(PdfVlmConverter):
    LOC_KIND = "document"

    def __init__(self, path: str, assets_dir, key_prefix: str, meta: dict | None = None):
        super().__init__(path, assets_dir, key_prefix, meta=meta, local_math=False, verify_model=None,
                         escalate_model=None)
        self.path = Path(path)

    def read(self, body: bytes) -> tuple[str, list[dict], dict]:
        if self.path.suffix.lower() in TEXT_EXT:
            return body.decode("utf-8", "replace"), [], {"reader": "plain text"}
        from .. import runtime
        work = CACHE / "documents" / self.sha[:24]
        if not (work / "doc.md").exists():
            work.mkdir(parents=True, exist_ok=True)
            src = work / ("source" + self.path.suffix.lower())
            src.write_bytes(body)
            p = runtime.run_worker("docling_convert.py", [str(src), str(work)], timeout=1800)
            if p.returncode or not (work / "doc.md").exists():
                raise RuntimeError(f"could not read {self.path.name}: {p.stderr.strip()[-400:]}")
        info = json.loads((work / "pictures.json").read_text())
        pics = [dict(x, path=str(work / x["file"])) if x.get("file") else x for x in info["pictures"]]
        return (work / "doc.md").read_text(encoding="utf-8"), pics, {
            "reader": f"Docling {info['docling_version']} ({info['format']} reader)", "title": info.get("title")}

    def convert(self) -> Doc:
        body = self.path.read_bytes()
        self.sha = sha256_bytes(body)
        url = self.path.resolve().as_uri()
        self.doc = Doc(route="document",
                       source={"url": url, "sha256": self.sha, "retrieved": time.strftime("%Y-%m-%d"),
                               "format": self.path.suffix.lstrip(".").upper() or "file"},
                       meta=dict(self.meta))
        md, pics, info = self.read(body)
        self.doc.source["format"] += f" via {info['reader']}"
        self.doc.add_source_file("article", url, self.sha, self.path.suffix.lstrip(".") or "file",
                                 retrieved=time.strftime("%Y-%m-%d"), parser=info["reader"])
        self.line_breaks, self.lexicon = [], set()        # no line-end hyphenation in a structured file
        self.cite_orig = {}
        self.to_blocks("<<PAGE 1>>\n\n" + md)
        for b in self.doc.blocks:
            b.pop("page", None)
            if b.get("loc"):
                b["loc"].pop("pages", None)
        self.finish_citations()
        self.attach_pictures(pics)
        self.doc.inventory = {"characters": len(md), "pictures": len(pics)}
        return self.doc

    def attach_pictures(self, pics: list[dict]):
        figs = [b for b in self.doc.blocks if b["type"] == "figure"]
        if len(figs) != len(pics):
            self.doc.notes.append(f"{len(pics)} pictures read but {len(figs)} figure positions found")
        n = 0
        for b, p in zip(figs, pics):
            b["images"] = []
            if not b.get("label"):
                b.update(unlabelled=True, region_label=f"picture {p['index'] + 1}",
                         nav=f"Unlabelled picture {p['index'] + 1}")
            if p.get("path"):
                n += 1
                name = f"{self.kp}-picture{n}.png"
                shutil.copyfile(p["path"], Path(self.assets_dir) / name)
                sha = sha256_bytes((Path(self.assets_dir) / name).read_bytes())
                b["images"].append(name)
                self.doc.assets.append({"file": name, "url": self.doc.source["url"], "sha256": sha,
                                        "loc": {"kind": "document", "picture": p["index"]}})
        self.doc.notes = [x for x in self.doc.notes if "artwork not yet cropped" not in x]
