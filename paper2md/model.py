"""Route-independent document model.

Every route produces a Doc. Inline text is Markdown with two conventions:
  * math is already delimited ($...$); display math is its own block;
  * citations are tokens  ⟦c:key1|key2⟧  whose keys index Doc.refs.
The renderer alone decides numbering and citation typography.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

CITE_RE = re.compile(r"⟦c:([^⟧]+)⟧")


def cite_token(keys: list[str]) -> str:
    keys = [k for i, k in enumerate(keys) if k and k not in keys[:i]]
    return "⟦c:" + "|".join(keys) + "⟧" if keys else ""


@dataclass
class Ref:
    key: str
    raw: str                       # original printed string, never modified
    fields: dict = field(default_factory=dict)   # structured fields if the source supplied them
    ids: dict = field(default_factory=dict)      # doi / arxiv / url / pmid found in the source
    resolution: dict | None = None               # filled by resolve.py
    loc: dict | None = None                      # where the entry sits in the source


@dataclass
class Doc:
    route: str
    source: dict                   # url, sha256, retrieved, version notes
    meta: dict                     # title, authors[], date, venue, doi, version_in_kb, source_url
    blocks: list[dict] = field(default_factory=list)
    refs: dict[str, Ref] = field(default_factory=dict)
    footnotes: dict[str, str] = field(default_factory=dict)
    assets: list[dict] = field(default_factory=list)
    inventory: dict = field(default_factory=dict)   # source-side counts for checks
    notes: list[str] = field(default_factory=list)  # conversion caveats
    # Durable record: every source file, every transformation, every
    # dropped source element and every citation occurrence, each with a source locator.
    source_files: list[dict] = field(default_factory=list)
    changes: list[dict] = field(default_factory=list)
    excluded: list[dict] = field(default_factory=list)
    cite_occurrences: list[dict] = field(default_factory=list)
    supplements: list[dict] = field(default_factory=list)      # discovered, each with a disposition
    cur_loc: dict | None = field(default=None, repr=False)   # converter's current source element

    def add(self, type_: str, **kw):
        kw["type"] = type_
        if kw.get("loc") is None:
            kw["loc"] = dict(self.cur_loc) if self.cur_loc else None
        self.blocks.append(kw)
        return kw

    def change(self, rule: str, before, after, loc: dict | None = None, **evidence):
        """Record one transformation of source content (reversible: before is kept)."""
        self.changes.append({"rule": rule, "before": before, "after": after,
                             "loc": loc or (dict(self.cur_loc) if self.cur_loc else None), **evidence})

    def exclude(self, text: str, loc: dict | None, cls: str, reason: str = ""):
        """Record a source element left out of the body: administrative, duplicate or furniture."""
        assert cls in ("administrative", "duplicate", "furniture", "bibliography"), cls
        self.excluded.append({"class": cls, "reason": reason, "text": text, "loc": loc})

    def cite(self, original: str, keys: list[str], loc: dict | None = None, status: str = "linked"):
        self.cite_occurrences.append({"original": original, "keys": list(keys), "status": status,
                                      "loc": loc or (dict(self.cur_loc) if self.cur_loc else None)})

    def add_source_file(self, role: str, url: str, sha256: str, fmt: str, **kw):
        self.source_files.append({"role": role, "url": url, "sha256": sha256, "format": fmt, **kw})
