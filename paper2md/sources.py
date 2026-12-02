"""Source identities and pinned editions.

Every structured source is fetched as one exact, versioned edition, and the matching PDF and
supplements come from that same edition:
  * PMC Open Access: the S3 record `PMCxxxx.N` lists the versioned JATS, PDF, figure files and
    supplementary files with their MD5s;
  * arXiv: the versioned id `NNNN.NNNNNvK` (HTML, PDF and source tarball share it);
  * Europe PMC preprints (PPR ids): full-text JATS of bioRxiv/medRxiv preprints that Europe PMC
    holds, used because bioRxiv itself refuses automated fetches.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET

from .util import get_json, http_get, ws

S3 = "https://pmc-oa-opendata.s3.amazonaws.com"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"


# ---------------------------------------------------------------- PMC Open Access (S3)
def s3_url(u: str) -> str:
    return S3 + "/" + u.split("s3://pmc-oa-opendata/", 1)[1].split("?", 1)[0]


def s3_md5(u: str) -> str | None:
    m = re.search(r"[?&]md5=([0-9a-f]{32})", u)
    return m.group(1) if m else None


def pmc_versions(pmcid: str) -> list[int]:
    body, _ = http_get(S3 + "/", {"list-type": "2", "prefix": pmcid + ".", "delimiter": "/"}, ttl_days=7)
    return sorted(int(v) for v in re.findall(r"<Prefix>" + pmcid + r"\.(\d+)/</Prefix>", body.decode()))


def pmc_record(pmcid: str, version: int | None = None) -> dict | None:
    """The S3 record of one PMC OA version (latest if not given), with `version`, `prefix` and
    `files`: [{role, name, url, md5}] for the article XML, PDF, figure media and supplements."""
    vers = pmc_versions(pmcid)
    if not vers:
        return None
    v = version or vers[-1]
    if v not in vers:
        raise RuntimeError(f"{pmcid} has no PMC OA version {v} (have {vers})")
    pref = f"{pmcid}.{v}"
    body, meta = http_get(f"{S3}/{pref}/{pref}.json", ttl_days=30)
    if meta["status"] != 200:
        return None
    rec = json.loads(body)
    rec.update(prefix=pref, version=v, all_versions=vers)
    files = []
    for role, key in (("article_xml", "xml_url"), ("article_pdf", "pdf_url")):
        if rec.get(key):
            files.append({"role": role, "url": s3_url(rec[key]), "md5": s3_md5(rec[key]),
                          "name": s3_url(rec[key]).rsplit("/", 1)[-1]})
    for u in rec.get("media_urls", []):
        files.append({"role": "media", "url": s3_url(u), "md5": s3_md5(u), "name": s3_url(u).rsplit("/", 1)[-1]})
    rec["files"] = files
    return rec


# ---------------------------------------------------------------- arXiv
ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def arxiv_api_entry(aid: str):
    """The arXiv API entry for one id, or None when the API is unavailable (it sometimes refuses
    clients with HTTP 403); callers then use arxiv_abs, which reads the same facts from the abstract page."""
    try:
        body, meta = http_get("https://export.arxiv.org/api/query", {"id_list": aid}, ttl_days=7)
        if meta["status"] != 200:
            return None
        e = ET.fromstring(body).find("a:entry", ATOM)
        return e if e is not None and e.findtext("a:title", namespaces=ATOM) else None
    except (RuntimeError, ET.ParseError):
        return None


def arxiv_abs(aid: str) -> dict:
    """Metadata from https://arxiv.org/abs/<id> (citation meta tags and submission history)."""
    import html as _html
    import time as _t
    base = re.sub(r"v\d+$", "", aid)
    body, meta = http_get(f"https://arxiv.org/abs/{base}", ttl_days=7)
    if meta["status"] != 200:
        raise RuntimeError(f"arXiv abstract page for {base}: HTTP {meta['status']}")
    page = body.decode("utf-8", "replace")

    def tags(name):
        return [_html.unescape(x) for x in re.findall(rf'<meta name="{name}" content="([^"]*)"', page)]
    vers = []
    hist = page.split('class="submission-history"', 1)[-1].split("</div>", 1)[0]
    for v, d in re.findall(r"\[v(\d+)\]</(?:a></)?strong>\s*([A-Z][a-z]{2}, \d{1,2} [A-Z][a-z]{2} \d{4})", hist):
        vers.append({"v": int(v), "date": _t.strftime("%Y-%m-%d", _t.strptime(d, "%a, %d %b %Y"))})
    authors = []
    for a in tags("citation_author"):
        last, _, first = a.partition(",")
        authors.append(ws(f"{first} {last}") if first else ws(last))
    latest = max(vers, key=lambda x: x["v"]) if vers else None
    doi = re.search(r'href="https://doi\.org/(10\.[^"]+)"[^>]*>[^<]*</a>\s*</td>', page)
    jref = re.search(r'<td class="tablecell jref">([^<]+)</td>', page)
    return {"arxiv_id": base, "latest_version": f"{base}v{latest['v']}" if latest else base,
            "versions": vers, "title": ws((tags("citation_title") or [""])[0]), "authors": authors,
            "published": vers[0]["date"] if vers else None, "updated": latest["date"] if latest else None,
            "doi": doi.group(1) if doi and "arXiv" not in doi.group(1) else None,
            "journal_ref": ws(_html.unescape(jref.group(1))) if jref else None}


def arxiv_version(aid: str) -> str:
    """Versioned arXiv id: the given version, else the latest one now."""
    if re.search(r"v\d+$", aid):
        return aid
    e = arxiv_api_entry(aid)
    if e is not None:
        return e.findtext("a:id", namespaces=ATOM).rsplit("/", 1)[-1]
    return arxiv_abs(aid)["latest_version"]


# ---------------------------------------------------------------- Europe PMC
def europepmc(query: str, page_size: int = 3) -> list[dict]:
    j = get_json(f"{EPMC}/search", {"query": query, "format": "json", "resultType": "core", "pageSize": page_size})
    return (j or {}).get("resultList", {}).get("result", [])


def epmc_fulltext_ok(eid: str) -> bool:
    try:
        body, meta = http_get(f"{EPMC}/{eid}/fullTextXML", ttl_days=30)
        return meta["status"] == 200 and b"<body" in body
    except RuntimeError:
        return False


# ---------------------------------------------------------------- Crossref relations
def crossref_preprints(doi: str) -> list[str]:
    """Preprint DOIs registered for a published DOI (relation has-preprint)."""
    try:
        j = get_json(f"https://api.crossref.org/works/{doi}")
    except RuntimeError:
        return []
    rel = ((j or {}).get("message") or {}).get("relation") or {}
    return [r["id"].lower() for r in rel.get("has-preprint", []) if r.get("id-type") == "doi"]
