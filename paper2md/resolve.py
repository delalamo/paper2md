"""Reference identity + latest-version resolution, using free scholarly APIs.

Order of evidence for each cited work:
  1. identifiers printed in the source (DOI, arXiv id, OpenReview id)
  2. title/author search (OpenAlex, Crossref) — accepted only with title + first-author agreement
  3. version links: Crossref is-preprint-of, bioRxiv 'published', arXiv DOI field,
     OpenAlex published locations, Semantic Scholar venue/DOI, sibling records with the same title
An LLM is used only to (a) parse unstructured reference strings and (b) adjudicate near-miss matches.
Every decision is recorded with its evidence; nothing is invented when evidence is missing.
"""
from __future__ import annotations

import concurrent.futures as cf
import re
import xml.etree.ElementTree as ET

from rapidfuzz import fuzz

from . import llm
from .model import Doc, Ref
from .util import get_json, http_get, norm_name, norm_title, post_json, ws

TYPE_RANK = {"journal": 5, "conference": 4, "book": 3, "preprint": 1, "other": 0}
CR_TYPES = {"journal-article": "journal", "proceedings-article": "conference", "posted-content": "preprint",
            "book-chapter": "book", "book": "book", "monograph": "book", "edited-book": "book",
            "reference-entry": "other", "report": "other", "dissertation": "other"}
CR_REJECT = {"dataset", "peer-review", "component", "grant", "journal-issue", "journal", "proceedings"}
SERIES = re.compile(r"lecture notes|communications in computer|advances in intelligent systems|"
                    r"studies in computational|methods in molecular biology", re.I)
ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
TITLE_OK, TITLE_NEAR = 92, 80


def soft(fn, *a, **kw):
    """Optional evidence source: a failure (rate limit, outage) must not sink the reference."""
    try:
        return fn(*a, **kw)
    except RuntimeError:
        return None


def tsim(a: str, b: str) -> float:
    a, b = norm_title(a), norm_title(b)
    if not a or not b:
        return 0.0
    return max(fuzz.ratio(a, b), fuzz.token_sort_ratio(a, b) if min(len(a), len(b)) > 25 else 0)


def split_name(full: str) -> dict:
    full = ws(full)
    if "," in full:
        fam, giv = full.split(",", 1)
        return {"family": fam.strip(), "given": giv.strip()}
    parts = full.split()
    if len(parts) == 1:
        return {"family": parts[0], "given": ""}
    i = len(parts) - 1
    while i > 1 and parts[i - 1].lower() in ("van", "von", "de", "der", "den", "da", "di", "le", "la", "del", "du"):
        i -= 1
    return {"family": " ".join(parts[i:]), "given": " ".join(parts[:i])}


def author_ok(first_family: str | None, authors: list[dict]) -> bool | None:
    if not first_family or not authors:
        return None
    f = norm_name(first_family)
    fams = [norm_name(a.get("family") or a.get("literal") or "") for a in authors[:3]]
    return any(f and (f == x or (len(f) > 3 and (f in x or x in f))) for x in fams if x)


def year_of(s: str) -> int | None:
    ys = re.findall(r"\b(19[5-9]\d|20[0-4]\d)\b", s or "")
    return int(ys[-1]) if ys else None


# ---------------------------------------------------------------- sources
def crossref_work(doi: str) -> dict | None:
    j = soft(get_json, f"https://api.crossref.org/works/{doi}")
    return j["message"] if j else None


def cr_cand(m: dict, how: str) -> dict | None:
    if m.get("type") in CR_REJECT:
        return None
    def year(field):
        dp = (m.get(field) or {}).get("date-parts") or [[None]]
        return dp[0][0]
    title = re.sub(r"<[^>]+>", "", (m.get("title") or [""])[0])
    sub = (m.get("subtitle") or [""])
    if sub and sub[0] and not title.endswith(sub[0]):
        title = f"{title}: {re.sub(r'<[^>]+>', '', sub[0])}"
    authors = []
    for a in m.get("author", []):
        if a.get("family"):
            authors.append({"family": a["family"], "given": a.get("given", "")})
        elif a.get("name"):
            authors.append({"literal": a["name"]})
    typ = CR_TYPES.get(m.get("type"), "other")
    online = (m.get("published-online") or m.get("posted") or {}).get("date-parts", [[None]])[0]
    return {
        "source": "crossref", "how": how, "type": typ, "title": ws(title), "authors": authors,
        "container": next((ws(x) for x in (m.get("container-title") or []) if not SERIES.search(x)),
                          ws((m.get("container-title") or [""])[0])) or (m.get("institution") or [{}])[0].get("name", ""),
        "series": next((ws(x) for x in (m.get("container-title") or []) if SERIES.search(x)), None),
        "container_short": ws((m.get("short-container-title") or [""])[0]),
        "volume": m.get("volume"), "issue": m.get("issue"),
        "pages": m.get("page") or m.get("article-number"),
        "year": year("published-print") if m.get("volume") and year("published-print") else year("issued"),
        "online_date": "-".join(str(x).zfill(2) for x in online if x) if online and online[0] else None,
        "doi": m.get("DOI", "").lower(), "url": f"https://doi.org/{m.get('DOI')}",
        "publisher": m.get("publisher"), "cr_type": m.get("type"),
        "relation": m.get("relation", {}),
    }


def arxiv_batch(ids: list[str]) -> dict:
    out = {}
    ids = sorted(set(ids))
    api_ok = True
    for k in range(0, len(ids), 50):
        chunk = ids[k:k + 50]
        try:
            body, meta = http_get("https://export.arxiv.org/api/query",
                                  {"id_list": ",".join(chunk), "max_results": len(chunk)}, ttl_days=14)
            entries = ET.fromstring(body).findall("a:entry", ATOM) if meta["status"] == 200 else None
        except (RuntimeError, ET.ParseError):
            entries = None
        if entries is None:
            api_ok = False
            break
        for e in entries:
            vid = (e.findtext("a:id", namespaces=ATOM) or "").rsplit("/abs/", 1)[-1]
            base = re.sub(r"v\d+$", "", vid)
            if not e.findtext("a:title", namespaces=ATOM):
                continue
            out[base] = {
                "source": "arxiv", "type": "preprint", "title": ws(e.findtext("a:title", namespaces=ATOM)),
                "authors": [split_name(a.findtext("a:name", namespaces=ATOM)) for a in e.findall("a:author", ATOM)],
                "container": "arXiv", "container_short": "arXiv", "volume": None, "issue": None, "pages": None,
                "year": int(e.findtext("a:published", namespaces=ATOM)[:4]),
                "updated": e.findtext("a:updated", namespaces=ATOM)[:10],
                "doi": None, "url": f"https://arxiv.org/abs/{vid}", "arxiv_version": vid,
                "arxiv_doi": (e.findtext("arxiv:doi", namespaces=ATOM) or "").lower() or None,
                "journal_ref": e.findtext("arxiv:journal_ref", namespaces=ATOM),
            }
    if not api_ok:      # API refused: one abstract page per id (same facts, slower)
        from .sources import arxiv_abs
        for aid in ids:
            if aid in out:
                continue
            try:
                a = arxiv_abs(aid)
            except RuntimeError:
                continue
            if not a["title"] or not a["published"]:
                continue
            out[aid] = {"source": "arxiv", "type": "preprint", "title": a["title"],
                        "authors": [split_name(n) for n in a["authors"]], "container": "arXiv",
                        "container_short": "arXiv", "volume": None, "issue": None, "pages": None,
                        "year": int(a["published"][:4]), "updated": a["updated"], "doi": None,
                        "url": f"https://arxiv.org/abs/{a['latest_version']}", "arxiv_version": a["latest_version"],
                        "arxiv_doi": (a["doi"] or "").lower() or None, "journal_ref": a["journal_ref"]}
    return out


S2_FIELDS = "title,venue,year,externalIds,publicationVenue,journal,authors,publicationDate,publicationTypes"


def s2_batch(ids: list[str]) -> dict:
    out = {}
    ids = sorted(set(ids))
    for k in range(0, len(ids), 400):
        chunk = ids[k:k + 400]
        res = post_json("https://api.semanticscholar.org/graph/v1/paper/batch", {"ids": chunk},
                        params={"fields": S2_FIELDS})
        if not res:
            continue
        for q, r in zip(chunk, res):
            if r:
                out[q] = r
    return out


def openalex_by_doi(doi: str) -> dict | None:
    return soft(get_json, f"https://api.openalex.org/works/doi:{doi}")


def openalex_title_search(title: str) -> list[dict]:
    t = re.sub(r"[,:|!?()\[\]{}\"'*]", " ", title)
    j = soft(get_json, "https://api.openalex.org/works", {"filter": f"title.search:{t[:250]}", "per-page": 10})
    return (j or {}).get("results", [])


PMLR_ICML = {28: 2013, 32: 2014, 37: 2015, 48: 2016, 70: 2017, 80: 2018, 97: 2019, 119: 2020, 139: 2021,
             162: 2022, 202: 2023, 235: 2024, 267: 2025}


def url_year(u: str) -> int | None:
    m = re.search(r"(?:neurips\.cc|nips\.cc)/paper(?:_files/paper)?/(\d{4})/", u)
    if m:
        return int(m.group(1))
    m = re.search(r"proceedings\.mlr\.press/v(\d+)/", u)
    if m and int(m.group(1)) in PMLR_ICML:
        return PMLR_ICML[int(m.group(1))]
    return None


PROC_HOSTS = ("proceedings.mlr.press", "proceedings.neurips.cc", "papers.nips.cc", "openreview.net",
              "aclanthology.org", "openaccess.thecvf.com", "ojs.aaai.org", "ijcai.org", "jmlr.org",
              "dl.acm.org", "ieeexplore.ieee.org", "link.springer.com", "papers.neurips.cc", "www.jmlr.org",
              "proceedings.iclr.cc", "www.ecva.net", "www.isca-archive.org", "www.isca-speech.org")


def oa_cands(w: dict, how: str) -> list[dict]:
    """Published locations of an OpenAlex work (one candidate per location)."""
    out = []
    authors = [split_name(a.get("raw_author_name") or a["author"].get("display_name", ""))
               for a in w.get("authorships", []) if a.get("author")]
    doi = (w.get("doi") or "").replace("https://doi.org/", "").lower()
    b = w.get("biblio") or {}
    for loc in w.get("locations", []):
        src = loc.get("source") or {}
        st = src.get("type")
        if not loc.get("is_published") and loc.get("version") != "publishedVersion":
            continue
        typ = {"journal": "journal", "conference": "conference", "book series": "book",
               "ebook platform": "book"}.get(st)
        if not typ:
            continue
        pages = b.get("first_page") and (b["first_page"] + ("–" + b["last_page"] if b.get("last_page")
                                                            and b["last_page"] != b["first_page"] else ""))
        lp = loc.get("landing_page_url") or ""
        m = re.search(r"doi\.org/(10\.[^\s?#]+)", lp)
        loc_doi = m.group(1).lower() if m else (doi if doi and not doi.startswith("10.48550") and len(
            [x for x in w.get("locations", []) if x.get("is_published")]) <= 1 else None)
        if loc_doi and loc_doi.startswith("10.48550"):
            loc_doi = None
        host = re.sub(r"^https?://", "", loc.get("landing_page_url") or "").split("/")[0].lower()
        if not loc_doi and not any(host == h or host.endswith("." + h) for h in PROC_HOSTS):
            continue  # repository/portal pages are not venues
        yr = url_year(loc.get("landing_page_url") or "") or w.get("publication_year")
        out.append({"source": "openalex", "how": how, "type": typ, "title": ws(w.get("title") or ""),
                    "authors": authors, "container": src.get("display_name") or "",
                    "container_short": src.get("abbreviated_title") or "",
                    "volume": b.get("volume"), "issue": b.get("issue"), "pages": pages,
                    "year": yr, "doi": loc_doi,
                    "url": f"https://doi.org/{loc_doi}" if loc_doi else loc.get("landing_page_url"),
                    "openalex": w.get("id")})
    return out


def openreview_search(title: str) -> dict | None:
    """Accepted OpenReview paper with this title (ICLR, TMLR, some workshops)."""
    for url, params in (("https://api.openreview.net/notes/search",
                         {"term": title, "content": "all", "group": "all", "source": "forum", "limit": 10}),
                        ("https://api2.openreview.net/notes/search",
                         {"term": title, "type": "terms", "content": "title", "source": "forum", "limit": 10})):
        j = soft(get_json, url, params)
        for n in (j or {}).get("notes", []):
            c = n.get("content", {})
            t = c.get("title")
            t = t.get("value") if isinstance(t, dict) else t
            v = c.get("venue")
            v = v.get("value") if isinstance(v, dict) else v
            if not t or tsim(t, title) < 95 or not v:
                continue
            if re.search(r"submitted|withdrawn|rejected|desk", v, re.I):
                continue
            if "dblp.org" in str(c.get("venueid", "")):
                continue  # DBLP mirror records, not OpenReview-hosted papers
            yr = re.search(r"(20\d\d)", v)
            a = c.get("authors")
            a = a.get("value") if isinstance(a, dict) else a
            return {"source": "openreview", "type": "conference" if "conference" in v.lower() or "iclr" in v.lower()
                    else "journal" if "tmlr" in v.lower() or "transactions" in v.lower() else "conference",
                    "title": ws(t), "authors": [split_name(x) for x in (a or [])],
                    "container": re.sub(r"\s+(Conference|Poster|Oral|Spotlight|notable.*|Main.*)$", "", v).strip(),
                    "container_short": "", "volume": None, "issue": None, "pages": None,
                    "year": int(yr.group(1)) if yr else None, "doi": None,
                    "url": f"https://openreview.net/forum?id={n.get('forum') or n.get('id')}"}
    return None


def crossref_search(raw: str, title: str | None) -> list[dict]:
    params = {"rows": 5}
    if title:
        params["query.bibliographic"] = title
    else:
        params["query.bibliographic"] = raw[:300]
    j = soft(get_json, "https://api.crossref.org/works", params)
    return [m for m in (j or {}).get("message", {}).get("items", [])]


def biorxiv_published(doi: str) -> str | None:
    for server in ("biorxiv", "medrxiv"):
        j = soft(get_json, f"https://api.biorxiv.org/details/{server}/{doi}")
        if j and j.get("collection"):
            p = j["collection"][-1].get("published")
            if p and p != "NA":
                return p.lower()
    return None


# ---------------------------------------------------------------- seeds
def seed(ref: Ref) -> dict:
    f = ref.fields
    title = f.get("title") or ""
    title = re.sub(r"[*_]", "", title).strip().rstrip(".")
    fam = None
    if f.get("authors"):
        a0 = f["authors"][0]
        fam = a0.get("family") or a0.get("literal")
    elif f.get("authors_raw"):
        first = re.split(r",| and ", f["authors_raw"])[0]
        fam = split_name(first)["family"]
    ids = dict(ref.ids)
    m = re.search(r"openreview\.net/(?:forum|pdf)\?id=([\w-]+)", ids.get("url", ""))
    if m:
        ids["openreview"] = m.group(1)
    if ids.get("doi"):
        ids["doi"] = ids["doi"].lower().rstrip(".")
        if ids["doi"].startswith("10.48550/arxiv."):
            ids.setdefault("arxiv", ids["doi"].split("arxiv.", 1)[1])
    return {"title": title, "first_family": fam, "year": int(f["year"]) if str(f.get("year", "")).isdigit()
            else year_of(ref.raw), "ids": ids, "raw": ref.raw}


PARSE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["refs"], "properties": {"refs": {
    "type": "array", "items": {"type": "object", "additionalProperties": False,
                               "required": ["key", "title", "first_author_family", "year", "venue", "doi", "arxiv"],
                               "properties": {"key": {"type": "string"}, "title": {"type": "string"},
                                              "first_author_family": {"type": "string"}, "year": {"type": "string"},
                                              "venue": {"type": "string"}, "doi": {"type": "string"},
                                              "arxiv": {"type": "string"}}}}}}


def llm_parse(seeds: dict[str, dict]) -> int:
    """Fill title/author/year for unstructured reference strings, in batches. Returns #parsed."""
    todo = [k for k, s in seeds.items() if not s["title"] and len(s["raw"]) > 25]
    for k0 in range(0, len(todo), 15):
        chunk = todo[k0:k0 + 15]
        listing = "\n".join(f"{k}\t{seeds[k]['raw']}" for k in chunk)
        try:
            res, _ = llm.chat_json(llm.CHEAP_TEXT, [{"role": "user", "content":
            "Parse each bibliography string (key<TAB>string) into fields. Copy the title exactly as printed "
            "(no quotes). Use empty strings for anything not printed; never guess an identifier.\n\n" + listing}],
            PARSE_SCHEMA, max_tokens=12000, tag="ref-parse")
        except ValueError:
            continue  # unparsed strings fall back to raw-string search
        for r in res["refs"]:
            s = seeds.get(r["key"])
            if not s:
                continue
            s["title"] = r["title"].strip().rstrip(".")
            s["first_family"] = s["first_family"] or r["first_author_family"] or None
            s["year"] = s["year"] or (int(r["year"]) if r["year"].isdigit() else None)
            if r["arxiv"] and "arxiv" not in s["ids"] and re.fullmatch(r"\d{4}\.\d{4,5}", r["arxiv"]):
                s["ids"]["arxiv"] = r["arxiv"]
            if r["doi"] and "doi" not in s["ids"] and r["doi"].lower() in s["raw"].lower():
                s["ids"]["doi"] = r["doi"].lower()
            s["parsed_by_llm"] = True
    return len(todo)


ADJ_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["choice", "reason"],
              "properties": {"choice": {"type": "integer"}, "reason": {"type": "string"}}}


def adjudicate(raw: str, cands: list[dict]) -> tuple[int, str]:
    listing = "\n".join(f"[{i}] {c['title']} | {', '.join((a.get('family') or a.get('literal') or '') for a in c['authors'][:4])}"
                        f" | {c.get('container')} | {c.get('year')}" for i, c in enumerate(cands))
    res, _ = llm.chat_json(llm.CHEAP_TEXT, [{"role": "user", "content":
        "Which candidate record is the SAME WORK as this bibliography entry (same paper; a later published "
        "version of the same preprint counts as the same work, a different paper by the same authors does not)? "
        "Answer -1 if none is clearly the same work.\n\nEntry: " + raw + "\n\nCandidates:\n" + listing}],
        ADJ_SCHEMA, max_tokens=400, tag="ref-adjudicate")
    return res["choice"], res["reason"]


# ---------------------------------------------------------------- per-reference resolution
PREPRINT_WORDS = re.compile(r"arxiv|preprint|biorxiv|medrxiv|chemrxiv|ssrn|corr\b|research square", re.I)


def affinity(h: dict, s: dict) -> tuple:
    """How well a verified hit matches the *printed* citation (venue words, year)."""
    raw = norm_title(s["raw"])
    venue = norm_title(h.get("container") or "")
    vwords = [w for w in venue.split() if len(w) > 3 and w not in ("conference", "international", "proceedings",
                                                                     "journal", "annual", "transactions")]
    vscore = sum(w in raw for w in vwords) / max(1, len(vwords)) if vwords else 0
    if h["type"] == "preprint" and PREPRINT_WORDS.search(s["raw"]):
        vscore = 1
    yscore = -abs((h.get("year") or 0) - s["year"]) if s.get("year") and h.get("year") else -5
    return (round(vscore, 1), yscore, bool(h.get("doi")), TYPE_RANK[h["type"]])


def arxiv_id_of(c: dict) -> str | None:
    for u in [c.get("url") or ""] + list((c.get("ids") or {}).values()):
        m = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", str(u))
        if m:
            return m.group(1)
    if c.get("doi", "") and str(c.get("doi")).startswith("10.48550/arxiv."):
        return c["doi"].split("arxiv.", 1)[1]
    return None

def resolve_one(s: dict, ax: dict, s2: dict) -> dict:
    ids, ev, cands, flags = s["ids"], [], [], []
    identity = None

    def add(c, why):
        if c:
            c["why"] = why
            cands.append(c)
        return c

    # 1. DOI printed in the source
    if ids.get("doi") and not ids["doi"].startswith("10.48550"):
        m = crossref_work(ids["doi"])
        if m:
            c = cr_cand(m, "printed DOI")
            if c and s["title"] and tsim(c["title"], s["title"]) < TITLE_NEAR:
                flags.append(f"printed DOI {ids['doi']} resolves to a different title: '{c['title'][:80]}'")
                ev.append(f"https://doi.org/{ids['doi']}")
            elif c:
                identity = add(c, "printed DOI")
                ev.append(c["url"])
        else:
            flags.append(f"printed DOI not found in Crossref: {ids['doi']}")
    # 2. arXiv id
    a = ax.get(ids.get("arxiv", ""))
    if a:
        if s["title"] and tsim(a["title"], s["title"]) < TITLE_NEAR:
            flags.append(f"arXiv id {ids['arxiv']} has a different title: '{a['title'][:80]}'")
        else:
            add(dict(a), "arXiv id")
            identity = identity or a
            ev.append(a["url"])
    # 3. search when no identifier worked
    if not identity and (s["title"] or len(s["raw"]) > 30):
        hits = []
        for m in crossref_search(s["raw"], s["title"] or None):
            c = cr_cand(m, "crossref search")
            if c:
                hits.append(c)
        if s["title"]:
            for w in openalex_title_search(s["title"]):
                pubs = oa_cands(w, "openalex search")
                hits.extend(pubs)
                if not pubs:  # preprint-only record: keep as identity evidence
                    loc = (w.get("primary_location") or {})
                    hits.append({"source": "openalex", "type": "preprint" if (loc.get("source") or {}).get("type") == "repository" else "other",
                                 "title": ws(w.get("title") or ""), "authors": [split_name(x["author"].get("display_name", ""))
                                 for x in w.get("authorships", [])], "container": (loc.get("source") or {}).get("display_name", ""),
                                 "container_short": "", "volume": None, "issue": None, "pages": None,
                                 "year": w.get("publication_year"), "doi": None, "url": loc.get("landing_page_url"),
                                 "ids": w.get("ids", {})})
            if s["first_family"]:
                j = soft(get_json, "https://api.openalex.org/works",
                         {"search": f"{s['title'][:200]} {s['first_family']}", "per-page": 8})
                for w in (j or {}).get("results", []):
                    hits.extend(oa_cands(w, "openalex title+author search") or [])
        q = s["title"] or s["raw"]
        good, near = [], []
        for h in hits:
            ts = tsim(h["title"], q) if s["title"] else fuzz.partial_ratio(norm_title(h["title"]), norm_title(s["raw"]))
            ao = author_ok(s["first_family"], h["authors"])
            yr_ok = not (s["year"] and h.get("year")) or -1 <= h["year"] - s["year"] <= 3
            if ts >= TITLE_OK and ao is not False and yr_ok:
                good.append(h)
            elif ts >= TITLE_NEAR:
                near.append(h)
        if good:
            for h in good:
                add(h, h.get("how", "search"))
            identity = max(good, key=lambda h: affinity(h, s))
            ev.append(identity.get("url") or "")
        elif near:
            choice, reason = adjudicate(s["raw"], near[:5])
            if 0 <= choice < len(near[:5]):
                identity = add(near[choice], "llm-adjudicated near match")
                flags.append(f"identity chosen by LLM adjudication: {reason[:160]}")
    if not identity:
        return {"status": "unresolved", "flags": flags or ["no identifier and no verified search match"],
                "seed": {k: s[k] for k in ("title", "first_family", "year")}}

    title = identity["title"]
    fam = s["first_family"] or ((identity["authors"] or [{}])[0].get("family"))
    # 4. version links → published / latest
    for c in list(cands):
        if c.get("source") == "crossref" and c.get("cr_type") == "posted-content":
            for rel in c.get("relation", {}).get("is-preprint-of", []):
                m = crossref_work(rel["id"]) if rel.get("id-type") == "doi" else None
                if m:
                    add(cr_cand(m, "crossref is-preprint-of"), "crossref is-preprint-of")
            if c["doi"].startswith("10.1101/"):
                p = biorxiv_published(c["doi"])
                if p:
                    m = crossref_work(p)
                    if m:
                        add(cr_cand(m, "bioRxiv published"), "bioRxiv published")
    arx = ids.get("arxiv") or next((x for x in (arxiv_id_of(c) for c in cands) if x), None)
    cited_preprint = identity["type"] == "preprint" or bool(PREPRINT_WORDS.search(s["raw"]))
    if arx and not a:
        a = arxiv_batch([arx]).get(arx)
        if a:
            add(dict(a), "arXiv id from registry record")
    if arx and f"ARXIV:{arx}" not in s2:
        r1 = soft(get_json, f"https://api.semanticscholar.org/graph/v1/paper/ARXIV:{arx}", {"fields": S2_FIELDS},
                  retries=1) if not any(TYPE_RANK[c["type"]] >= 4 and c.get("url") for c in cands) else None
        if r1:
            s2 = dict(s2)
            s2[f"ARXIV:{arx}"] = r1
    if a and a.get("arxiv_doi"):
        m = crossref_work(a["arxiv_doi"])
        if m:
            add(cr_cand(m, "arXiv DOI field"), "arXiv DOI field")
    if arx:
        w = openalex_by_doi(f"10.48550/arxiv.{arx}")
        if w:
            for c in oa_cands(w, "openalex merged record"):
                add(c, "openalex merged record")
        r = s2.get(f"ARXIV:{arx}")
        if r:
            d = (r.get("externalIds") or {}).get("DOI")
            if d and not d.lower().startswith("10.48550"):
                m = crossref_work(d)
                if m:
                    add(cr_cand(m, "semantic scholar DOI"), "semantic scholar DOI")
            pv = r.get("publicationVenue") or {}
            if pv.get("type") in ("conference", "journal") and not any(TYPE_RANK[c["type"]] >= 4 for c in cands):
                add({"source": "s2", "type": pv["type"], "title": r.get("title") or title,
                     "authors": [split_name(x["name"]) for x in r.get("authors", [])],
                     "container": pv.get("name"), "container_short": (pv.get("alternate_names") or [""])[0]
                     if len((pv.get("alternate_names") or [""])[0]) < 12 else "",
                     "volume": None, "issue": None, "pages": None, "year": r.get("year"), "doi": None,
                     "url": None, "dblp": (r.get("externalIds") or {}).get("DBLP")}, "semantic scholar venue")
    if not any(TYPE_RANK[c["type"]] >= 4 and c.get("url") for c in cands) and title and (
            re.search(r"learning representations|iclr|tmlr|openreview", s["raw"], re.I)
            or any(re.search(r"learning representations|transactions on machine learning", str(c.get("container")), re.I)
                   for c in cands)):
        add(soft(openreview_search, title), "openreview search (same title)")
    # sibling records with the same title (split preprint/proceedings records)
    if not any(TYPE_RANK[c["type"]] >= 4 and c.get("url") for c in cands) and title:
        for w in openalex_title_search(title):
            if tsim(w.get("title") or "", title) >= 95 and author_ok(fam, [split_name(x["author"].get("display_name", ""))
                                                                          for x in w.get("authorships", [])]) is not False:
                for c in oa_cands(w, "openalex sibling record"):
                    add(c, "openalex sibling record (same title + first author)")

    # 5. choose. Same work only. A preprint is upgraded to its published version; a cited
    #    conference/journal paper is never swapped for a later extended version.
    same = [c for c in cands if tsim(c["title"], title) >= TITLE_NEAR or c["why"] in
            ("crossref is-preprint-of", "bioRxiv published", "arXiv DOI field", "semantic scholar DOI",
             "openalex merged record")]
    if cited_preprint:
        best = max(same, key=lambda c: (TYPE_RANK[c["type"]], bool(c.get("doi")), bool(c.get("url")),
                                        c.get("year") or 0))
        if best["type"] == "preprint":   # stay a preprint: newest version
            best = max(same, key=lambda c: (c.get("source") == "arxiv", c.get("year") or 0))
    else:
        best = identity
        better = [c for c in same if c["type"] == identity["type"] and affinity(c, s)[:2] >= affinity(identity, s)[:2]
                  and (c.get("doi") and not identity.get("doi"))]
        if better:
            best = better[0]
    # Authoritative bibliographic fields come from Crossref whenever a DOI is known.
    if best.get("doi") and best.get("source") != "crossref":
        m = crossref_work(best["doi"])
        c = cr_cand(m, "crossref enrichment") if m else None
        if c and tsim(c["title"], best["title"]) >= TITLE_NEAR:
            c["why"] = best.get("why", "") + " + crossref enrichment"
            best = c
    # The published record often lacks structured authors in OpenAlex/S2; fall back to the identity's.
    if not best.get("authors"):
        best["authors"] = identity["authors"]
    if best["type"] in ("conference",) and not best.get("url"):
        flags.append("published venue known (Semantic Scholar) but no proceedings URL; linking preprint")
        best = dict(best)
        best["url"] = next((c["url"] for c in same if c.get("source") == "arxiv"), None)
        best["preprint_url"] = best["url"]
    relation = "same"
    printed_preprint = bool(PREPRINT_WORDS.search(s["raw"])) or bool(s["ids"].get("arxiv")) or \
        str(s["ids"].get("doi", "")).startswith(("10.1101/", "10.48550/"))
    if best["type"] != "preprint" and printed_preprint:
        relation = "preprint → published version"
    elif best["type"] != "preprint" and identity["type"] == "preprint":
        relation = "printed venue located (registry record was preprint-only)"
    elif best.get("source") == "arxiv" and s["raw"] and re.search(r"v\d+\b", s["raw"]) and best["arxiv_version"] not in s["raw"]:
        relation = "arXiv latest version"
    if best["type"] != "preprint" and best.get("title") and tsim(best["title"], identity["title"]) < TITLE_OK:
        flags.append(f"title differs between versions: cited '{identity['title'][:70]}' → '{best['title'][:70]}'")
    if s["title"] and tsim(identity["title"], s["title"]) < TITLE_OK:
        flags.append("printed title differs from the registry title")
    if author_ok(s["first_family"], best["authors"]) is False:
        flags.append(f"first author '{s['first_family']}' not among first authors of chosen record")
    best = {k: v for k, v in best.items() if k not in ("relation",)}
    return {"status": "resolved" if not any("LLM" in f for f in flags) else "resolved_llm",
            "chosen": best, "identity_source": identity.get("why") or identity.get("source"),
            "relation": relation, "flags": flags,
            "evidence": sorted({e for e in ev + [c.get("url") for c in same] if e}),
            "alternatives": [{k: c.get(k) for k in ("type", "container", "year", "doi", "url", "why")}
                             for c in same if c is not best][:6]}


def resolve_doc(doc: Doc, workers: int = 6) -> dict:
    seeds = {k: seed(r) for k, r in doc.refs.items()}
    n_parsed = llm_parse(seeds)
    ax = arxiv_batch([s["ids"]["arxiv"] for s in seeds.values() if s["ids"].get("arxiv")])
    s2 = s2_batch([f"ARXIV:{s['ids']['arxiv']}" for s in seeds.values() if s["ids"].get("arxiv")])
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(resolve_one, s, ax, s2): k for k, s in seeds.items()}
        for f in cf.as_completed(futs):
            k = futs[f]
            try:
                doc.refs[k].resolution = f.result()
            except Exception as e:  # keep going; record failure
                doc.refs[k].resolution = {"status": "error", "flags": [f"{type(e).__name__}: {e}"]}
            doc.refs[k].resolution["seed_parsed_by_llm"] = bool(seeds[k].get("parsed_by_llm"))
    st = [r.resolution["status"] for r in doc.refs.values()]
    return {"refs": len(st), "resolved": st.count("resolved"), "resolved_llm": st.count("resolved_llm"),
            "unresolved": st.count("unresolved"), "errors": st.count("error"), "llm_parsed": n_parsed,
            "upgraded_to_published": sum(1 for r in doc.refs.values()
                                         if (r.resolution or {}).get("relation") == "preprint → published version")}
