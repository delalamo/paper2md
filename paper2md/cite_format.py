"""One pinned formatter for the house citation style.

surname + initials; all authors through five, else first + *et al.*; upright title;
italic venue (abbreviation when verified); bold volume; pages/article no.; (year); DOI or canonical URL.
Missing fields stay missing.
"""
from __future__ import annotations

import re

from .model import Ref

VENUE_CANON = [  # verified long names for proceedings that registries spell inconsistently
    (r"neural information processing systems|neurips|nips", "Advances in Neural Information Processing Systems"),
    (r"^international conference on machine learning$|^icml", "Proceedings of the International Conference on Machine Learning"),
    (r"^iclr\b|international conference on learning representations", "International Conference on Learning Representations"),
]


def initials(given: str) -> str:
    out = []
    for part in re.split(r"\s+", given.strip()):
        if not part:
            continue
        if re.fullmatch(r"[A-Z]{2,4}", part):          # JATS style "MC" → "M. C."
            out.extend(f"{c}." for c in part)
            continue
        sub = [p for p in part.split("-") if p]
        out.append("-".join(f"{p[0].upper()}." for p in sub if p[0].isalpha()))
    return " ".join(o for o in out if o)


def fmt_author(a: dict) -> str:
    if a.get("literal"):
        return a["literal"]
    fam = a.get("family", "").strip()
    ini = initials(a.get("given", ""))
    return f"{fam}, {ini}" if ini else fam


def fmt_authors(authors: list[dict]) -> str:
    names = [fmt_author(a) for a in authors if fmt_author(a)]
    if not names:
        return ""
    if len(names) > 5:
        return f"{names[0]} *et al.*"
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " & " + names[-1]


def clean_title(t: str) -> str:
    t = re.sub(r"<(/?)(i|em)>", "*", t)
    t = re.sub(r"<(/?)(b|strong)>", "**", t)
    t = re.sub(r"<sub>(.*?)</sub>", r"<sub>\1</sub>", t)
    t = re.sub(r"<(?!/?su[bp]>)[^>]+>", "", t)
    t = t.replace("[[", r"\[\[").replace("|", r"\|")
    return re.sub(r"\s+", " ", t).strip()


def canon_venue(v: str) -> str:
    for pat, name in VENUE_CANON:
        if re.search(pat, v or "", re.I):
            return name
    return v


def end(s: str) -> str:
    s = s.rstrip()
    return s if re.search(r"[.?!]\**$", s) else s + "."


def format_ref(ref: Ref) -> str:
    r = ref.resolution or {}
    c = r.get("chosen")
    if not c:
        return ref.raw  # printed string kept verbatim; flagged in the report
    parts = []
    au = fmt_authors(c.get("authors") or [])
    if au:
        parts.append(end(au))
    if c.get("title"):
        parts.append(end(clean_title(c["title"])))
    typ = c.get("type")
    venue = c.get("container_short") if typ == "journal" and c.get("container_short") else c.get("container") or ""
    venue = canon_venue(clean_title(venue))
    vol = c.get("volume")
    url = c.get("url") or ""
    if not vol and "neural information processing" in venue.lower() and c.get("year"):
        vol = str(int(c["year"]) - 1987)          # NeurIPS volume numbering
    m = re.search(r"proceedings\.mlr\.press/v(\d+)/", url)
    if m and not vol:
        venue, vol = venue + " (PMLR)", m.group(1)
    pages = (c.get("pages") or "").replace("-", "–")
    tail = []
    if typ == "preprint":
        ver = c.get("arxiv_version")
        tail.append(f"Preprint at *{venue or 'arXiv'}*" + (f" {ver}" if ver else ""))
    elif venue:
        v = f"*{venue}*"
        if vol:
            v += f" **{vol}**"
        if pages:
            v += f", {pages}"
        tail.append(("in " if typ in ("conference", "book") else "") + v)
    if c.get("year"):
        tail.append(f"({c['year']})")
    if tail:
        parts.append(end(" ".join(tail)))
    if c.get("doi"):
        parts.append(f"[doi:{c['doi']}](https://doi.org/{c['doi']})")
    elif url:
        parts.append(f"[Source]({url})")
    return " ".join(parts)
