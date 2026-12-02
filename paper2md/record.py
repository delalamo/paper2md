"""Durable conversion record: the canonical Doc as JSON, and offline re-rendering from it.

out/<key>/doc.json holds everything the renderer needs (blocks with locators, refs with their
resolutions, footnotes, assets, source files, changes, exclusions, citation occurrences), so the
Markdown can be rebuilt without network access and every rendered object traced to its source.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from .model import Doc, Ref

RECORD_VERSION = 1
TOOL_VERSION = "paper2md 0.1"


def doc_to_dict(doc: Doc, render_args: dict) -> dict:
    d = {f.name: getattr(doc, f.name) for f in dataclasses.fields(doc) if f.name not in ("refs", "cur_loc")}
    d["refs"] = {k: dataclasses.asdict(r) for k, r in doc.refs.items()}
    return {"record_version": RECORD_VERSION, "tool": TOOL_VERSION, "render_args": render_args, "doc": d}


def doc_from_dict(rec: dict) -> tuple[Doc, dict]:
    d = dict(rec["doc"])
    refs = {k: Ref(**v) for k, v in d.pop("refs").items()}
    doc = Doc(**d)
    doc.refs = refs
    return doc, rec["render_args"]


def save(doc: Doc, path: Path, render_args: dict):
    path.write_text(json.dumps(doc_to_dict(doc, render_args), ensure_ascii=False, indent=1, default=str))


def load(path: Path) -> tuple[Doc, dict]:
    return doc_from_dict(json.loads(Path(path).read_text()))


def render_from(path: Path) -> tuple[str, object]:
    """Re-render offline from a saved record (no network, no LLM)."""
    from .render import Renderer
    doc, ra = load(path)
    rnd = Renderer(doc, ra["key"], ra.get("version_in_kb"))
    return rnd.render(), rnd


def record_checks(doc: Doc) -> dict:
    """Locator coverage and record integrity."""
    no_loc = [i for i, b in enumerate(doc.blocks) if not b.get("loc")]
    return {
        "blocks": len(doc.blocks),
        "blocks_without_locator": len(no_loc),
        "blocks_without_locator_examples": [{"i": i, "type": doc.blocks[i]["type"],
                                             "text": str(doc.blocks[i].get("text") or doc.blocks[i].get("tex") or "")[:80]}
                                            for i in no_loc[:5]],
        "changes": len(doc.changes),
        "changes_without_locator": sum(1 for c in doc.changes if not c.get("loc")),
        "excluded": len(doc.excluded),
        "excluded_without_text": sum(1 for e in doc.excluded if not (e.get("text") or "").strip()),
        "cite_occurrences": len(doc.cite_occurrences),
        "cite_unresolved": sum(1 for c in doc.cite_occurrences if c["status"] != "linked"),
        "source_files": len(doc.source_files),
        "source_files_without_hash": sum(1 for f in doc.source_files if not f.get("sha256")),
    }


if __name__ == "__main__":
    import sys
    md, _ = render_from(Path(sys.argv[1]))
    sys.stdout.write(md)
