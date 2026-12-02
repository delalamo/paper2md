"""Content-aware traversal shared by the HTML/XML routes.

No element is dropped by a blanket rule. Each element a converter does not turn into body
content gets a reasoned class — administrative, duplicate, furniture or bibliography — and is
recorded with its original text and locator (Doc.exclude). Scientific material (appendices,
asides with prose, footnote lists, graphical/TOC abstracts, data availability) is converted.
"""
from __future__ import annotations

import collections
import re

from .util import ws

# Section titles whose content is administrative metadata (kept in the record, not the body).
ADMIN_TITLE = re.compile(
    r"^\s*(acknowledge?ments?|author contributions?|contributions|competing (financial )?interests?|"
    r"conflicts? of interests?|declaration of interests?|funding|financial support|peer review( information)?|"
    r"publisher'?s note|reprints( and permissions)?|correspondence|additional information|ethics|"
    r"inclusion and diversity|citation|cite as|cite this|updates and corrections|reuse|bibtex|"
    r"author information|rights and permissions|about this article|discussion and review)\b", re.I)
# Titles of material that is part of the bibliography or footnotes the converter already holds.
DUP_TITLE = re.compile(r"^\s*(references?|bibliography|footnotes|notes|works cited)\s*$", re.I)


def words(s: str) -> int:
    return len(re.findall(r"[A-Za-z]{2,}", s or ""))


def classify_html(tag) -> tuple[str, str]:
    """('content', '') for an element to convert, else (class, reason) for the record."""
    n = tag.name
    cls = " ".join(tag.get("class") or [])
    if n in ("script", "style", "noscript", "template", "link", "meta"):
        return "furniture", "not rendered"
    if n in ("button", "form", "input", "select", "textarea"):
        return "furniture", "interactive control"
    if n in ("nav", "d-contents") or re.search(r"\b(toc|table-of-contents|breadcrumb|pagination)\b", cls):
        return "duplicate", "navigation / table of contents"
    if n in ("d-title", "d-byline"):
        return "administrative", "title and byline (kept in metadata)"
    if n in ("d-footnote-list", "d-citation-list"):
        return "duplicate", "generated list of footnotes/citations already held"
    if n in ("header", "footer"):
        if tag.find(class_=re.compile("footnote")) or tag.find("ol"):
            return "content", ""
        return "furniture", "site header/footer"
    if n == "aside":
        return ("content", "") if words(tag.get_text(" ")) >= 12 else ("furniture", "short aside")
    return "content", ""


def section_class(title: str) -> tuple[str, str]:
    if ADMIN_TITLE.match(title or ""):
        return "administrative", f"section '{ws(title)[:60]}'"
    if DUP_TITLE.match(title or ""):
        return "duplicate", f"section '{ws(title)[:60]}' (held as references/footnotes)"
    return "content", ""


SCIENTIFIC = re.compile(r"(\$[^$]+\$|⟦c:|\b(?:Fig(?:ure)?|Table|Eq(?:uation)?)\.?\s*\d)")


def text_accounting(source_text: str, doc) -> dict:
    """Every source word must reach the body, footnotes, references or the exclusion record."""
    def bag(s):
        return collections.Counter(w.lower() for w in re.findall(r"[A-Za-z]{3,}", s or ""))
    src = bag(source_text)
    parts = []
    for b in doc.blocks:
        for f in ("text", "caption", "md", "note", "tex"):
            parts.append(str(b.get(f) or ""))
        parts += list(b.get("items") or []) + list(b.get("lines") or [])
        parts.append(str(b.get("label") or ""))
    parts += list(doc.footnotes.values()) + [r.raw for r in doc.refs.values()]
    parts += [e["text"] for e in doc.excluded]
    parts += [str(c.get("before") or "") for c in doc.changes]       # recorded transformations
    parts += [str(v) for v in (doc.meta.get("title"), " ".join(doc.meta.get("authors") or []),
                               " ".join(doc.meta.get("keywords") or []))]
    out = bag(" ".join(parts))
    hit = sum(min(n, out[w]) for w, n in src.items())
    missing = sorted(((w, n - out[w]) for w, n in src.items() if n > out[w]), key=lambda x: -x[1])
    sci_excluded = [e["text"][:100] for e in doc.excluded
                    if e["class"] in ("furniture", "duplicate") and SCIENTIFIC.search(e["text"] or "")
                    and not e["reason"].startswith("HTML comment")]     # comments are never displayed
    return {"source_words": sum(src.values()), "recall": round(hit / max(1, sum(src.values())), 4),
            "most_missing": missing[:12], "scientific_text_in_excluded": sci_excluded[:5]}
