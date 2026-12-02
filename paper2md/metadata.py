"""Bibliographic metadata for the note's frontmatter, and the default citekey.

Structured sources (arXiv, JATS, web pages) carry their own metadata. For a PDF or other file the
title comes from the transcribed title heading, and the DOI or arXiv id is looked up (Crossref /
arXiv) only when the looked-up title matches the document's own title, so a DOI printed in a
reference or footer is never mistaken for the article's. Every lookup is recorded as a change.
"""
from __future__ import annotations

import re
import unicodedata

from .resolve import crossref_search, crossref_work, openalex_title_search, tsim
from .routes.arxiv_html import arxiv_meta
from .util import ws

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
DOI = re.compile(r"\b10\.\d{4,9}/[^\s\"<>,;]+[^\s\"<>,;.)\]]")
ARXIV = re.compile(r"arXiv:\s*(\d{4}\.\d{4,5})(v\d+)?", re.I)
FRONT = re.compile(r"@|\b(universit|institut|department|dept\.|laborator|school of|college|hospital|"
                   r"centre|center for|faculty|corresponding author|equal contribution|received|accepted|"
                   r"published online|copyright|©|licen[cs]e|orcid)", re.I)


def long_date(d: str | None) -> str:
    m = re.match(r"(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?", d or "")
    if not m:
        return ""
    y, mo, da = m.groups()
    return " ".join(x for x in (str(int(da)) if da else "", MONTHS[int(mo) - 1] if mo else "", y) if x)


def crossref_meta(doi: str) -> dict | None:
    m = crossref_work(doi)
    if not m:
        return None
    parts = (m.get("issued") or m.get("published") or {}).get("date-parts") or [[]]
    date = "-".join(f"{x:02d}" if i else str(x) for i, x in enumerate(parts[0] or []))
    authors = [ws(f"{a.get('given', '')} {a.get('family', '')}") or a.get("name", "") for a in m.get("author", [])]
    return {"title": ws(" ".join(m.get("title") or [])), "authors": [a for a in authors if a], "date": date or None,
            "venue": ws(" ".join(m.get("container-title") or [])) or m.get("publisher"), "doi": m.get("DOI", doi),
            "type": m.get("type")}


def doc_title(doc) -> str | None:
    hs = [b for b in doc.blocks if b["type"] == "heading" and not b.get("ns")]
    h1 = next((b for b in hs if b.get("printed_level") == 1), None)
    return (h1 or (hs[0] if hs else {})).get("text")


def front_text(doc, n: int = 4000) -> str:
    out = []
    for b in doc.blocks:
        if b.get("ns"):
            continue
        out.append(b.get("text") or b.get("caption") or "")
        if sum(map(len, out)) > n:
            break
    return " ".join(out)


def enrich(doc, ids: dict, extra_text: str = "") -> dict:
    """Fill missing title/authors/date/venue/doi. Returns {"how", "matched_title"} for the report."""
    m = doc.meta
    title = m.get("title") or doc_title(doc)
    how = "source"
    if not (m.get("authors") and m.get("date")):
        cands = []
        if ids.get("doi") or m.get("doi"):
            cands.append(("doi", ids.get("doi") or m.get("doi"), True))
        if ids.get("arxiv"):
            cands.append(("arxiv", ids["arxiv"], True))
        scan = front_text(doc)[:6000] + " " + (extra_text or "")[:8000]
        cands += [("arxiv", a, False) for a in dict.fromkeys(x[0] + x[1] for x in ARXIV.findall(scan))]
        cands += [("doi", d.rstrip("."), False) for d in dict.fromkeys(DOI.findall(scan))]
        for kind, val, given in cands:
            try:
                got = crossref_meta(val) if kind == "doi" else _arxiv(val)
            except Exception:
                got = None
            if not got or not got.get("title"):
                continue
            # given identifiers are trusted; found ones must match the document's own title
            if not given and (not title or tsim(got["title"], title) < 92):     # tsim is 0-100
                continue
            if got.get("edition") and not doc.source.get("edition"):
                doc.source["edition"] = got.pop("edition")
            got.pop("edition", None)
            for k, v in got.items():
                if v and not m.get(k) and k != "type":
                    m[k] = v
            how = f"{kind} {val} ({'supplied' if given else 'found in the document; title matched'})"
            doc.change("metadata looked up", val, {k: got.get(k) for k in ("title", "authors", "date", "venue")},
                       {"kind": "metadata"}, evidence=how)
            break
        else:
            if title and not m.get("authors"):
                for it in crossref_search("", title)[:5]:     # Crossref title search (keyless)
                    t = ws(" ".join(it.get("title") or []))
                    if t and tsim(t, title) >= 95:
                        got = crossref_meta(it["DOI"])
                        if got:
                            for k, v in got.items():
                                if v and not m.get(k) and k != "type":
                                    m[k] = v
                            how = f"Crossref title match {it['DOI']}"
                            doc.change("metadata looked up", title, it["DOI"], {"kind": "metadata"}, evidence=how)
                            break
            if title and not m.get("authors"):
                for w in openalex_title_search(title)[:5]:
                    if tsim(w.get("title") or "", title) >= 95:
                        m.setdefault("doi", (w.get("doi") or "").replace("https://doi.org/", "") or None)
                        m.setdefault("date", w.get("publication_date"))
                        m.setdefault("authors", [a["author"]["display_name"] for a in w.get("authorships", [])])
                        src = ((w.get("primary_location") or {}).get("source") or {})
                        m.setdefault("venue", src.get("display_name"))
                        how = f"OpenAlex title match {w.get('id')}"
                        doc.change("metadata looked up", title, w.get("id"), {"kind": "metadata"}, evidence=how)
                        break
    if not m.get("title"):
        m["title"] = title
    exclude_front_matter(doc)
    return {"how": how, "title": m.get("title")}


def _arxiv(aid: str) -> dict:
    """A versioned id (from the PDF's arXiv stamp) dates the note by that version, as the arXiv route does."""
    a = arxiv_meta(aid)
    v = re.search(r"v\d+$", aid)
    return {"title": a["title"], "authors": a["authors"], "date": a["updated"] if v else a["published"],
            "venue": "arXiv", "doi": f"10.48550/arXiv.{a['arxiv_id']}", "arxiv": a["arxiv_id"],
            "edition": aid if v else None}


def exclude_front_matter(doc):
    """Title-page lines (authors, affiliations, e-mails, banners) before the first section are
    metadata, not body text: move them to the exclusion record."""
    authors = {unicodedata.normalize("NFKD", a.split()[-1]).lower() for a in doc.meta.get("authors") or [] if a.split()}
    keep, cut = [], True
    title = (doc.meta.get("title") or "").strip().lower()
    for b in doc.blocks:
        if cut and b["type"] == "heading" and b["text"].strip().lower() != title:
            cut = False
        if cut and b["type"] == "para" and not b.get("ns") and len(b["text"]) < 400:
            words = {unicodedata.normalize("NFKD", w).lower() for w in re.findall(r"[^\W\d_]+", b["text"])}
            if FRONT.search(b["text"]) or (authors and len(words & authors) >= 1 and len(b["text"]) < 250):
                doc.exclude(b["text"], b.get("loc"), "administrative", "title-page front matter (kept as metadata)")
                continue
        keep.append(b)
    doc.blocks[:] = keep


def citekey(meta: dict, fallback: str = "paper") -> str:
    """firstauthorsurname + year (ASCII), e.g. ho2020; a file-name fallback without metadata."""
    a = (meta.get("authors") or [""])[0]
    sur = a.split(",")[0] if "," in a else (a.split()[-1] if a.split() else "")
    sur = unicodedata.normalize("NFKD", sur).encode("ascii", "ignore").decode().lower()
    sur = re.sub(r"[^a-z]", "", sur)
    y = (re.match(r"\d{4}", meta.get("date") or "") or [None])[0]
    if sur and y:
        return f"{sur}{y}"
    return re.sub(r"[^a-z0-9]+", "-", fallback.lower()).strip("-") or "paper"


def version_label(doc) -> str:
    """Edition only (what was converted), e.g. "arXiv 2006.11239v2, 16 December 2020"."""
    m, s = doc.meta, doc.source
    d = long_date(m.get("date"))
    if doc.route == "arxiv_html" or (s.get("edition") and re.match(r"\d{4}\.\d{4,5}v\d+", str(s.get("edition")))):
        return f"arXiv {s.get('edition') or ''}, {d}".replace(" ,", ",").strip(", ")
    if doc.route == "jats":
        ed = s.get("edition")
        return f"Published article, {d}" + (f" (PMC open-access version {ed})" if ed else "")
    if doc.route == "blog_html":
        return f"Web article, {d}".strip(", ")
    if (s.get("url") or "").startswith("file://") and not (m.get("doi") or m.get("venue")):
        fmt = (s.get("format") or "file").split()[0].rstrip(",")
        return f"Supplied {fmt} file" + (f", {d}" if d else "")
    kind = "Preprint" if (m.get("venue") or "").lower() in ("arxiv", "biorxiv", "medrxiv", "chemrxiv") else "Published article"
    return f"{kind}, {d}".strip(", ") if d else kind
