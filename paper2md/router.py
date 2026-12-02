"""Identifier → ordered source plan.

Given any of: arXiv id/URL, DOI, PMCID, PMID, web URL, PDF URL or local PDF path, return the
candidate sources best-first. Structured sources come first because they carry the author's TeX
and the original figure files; the PDF route (and figure cropping) is only the fallback.

Each candidate records why it was chosen and the reuse basis found (licence), so the
acquisition record is explicit.
"""
from __future__ import annotations

import re
from pathlib import Path

from .sources import arxiv_version, crossref_preprints, europepmc as epmc_search
from .util import http_get

ARXIV_RE = re.compile(r"(?:arxiv\.org/(?:abs|pdf|html)/|arxiv:|^)(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?(?:\.pdf)?$", re.I)
DOI_RE = re.compile(r"(10\.\d{4,9}/[^\s?#]+)")


def classify(ref: str) -> dict:
    r = ref.strip()
    if r.startswith("file://"):
        r = r[len("file://"):]
    if Path(r).expanduser().is_file():
        return {"kind": "file", "value": str(Path(r).expanduser().resolve())}
    m = re.search(r"\bPMC\d+\b", r)
    if m:
        return {"kind": "pmcid", "value": m.group(0)}
    if re.fullmatch(r"(?:pmid:)?\d{6,9}", r, re.I):
        return {"kind": "pmid", "value": re.sub(r"\D", "", r)}
    m = ARXIV_RE.search(r)
    if m and ("arxiv" in r.lower() or re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?", r)):
        return {"kind": "arxiv", "value": m.group(1), "version": m.group(2)}
    m = DOI_RE.search(r)
    if m:
        doi = m.group(1).rstrip(".").lower()
        if doi.startswith("10.48550/arxiv."):
            return {"kind": "arxiv", "value": doi.split("arxiv.", 1)[1], "version": None}
        return {"kind": "doi", "value": doi}
    if r.startswith("http"):
        return {"kind": "pdf_url" if r.lower().split("?")[0].endswith(".pdf") else "url", "value": r}
    raise ValueError(f"unrecognised identifier: {ref}")


IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"}
HTML_EXT = {".html", ".htm", ".xhtml", ".shtml"}


def file_cands(path: str) -> list:
    """A local file → its route, by content first and extension second."""
    p = Path(path)
    head = p.open("rb").read(4096)
    ext = p.suffix.lower()
    if head[:4] == b"%PDF":
        return [{"route": "pdf_vlm", "args": {"path": path}, "why": "local PDF supplied", "licence": None}]
    if ext in IMAGE_EXT:
        return [{"route": "pdf_vlm", "args": {"image": path}, "why": "local image supplied (read as a one-page PDF)",
                 "licence": None}]
    if ext in (".xml", ".nxml") and b"<article" in head:
        return [{"route": "jats", "args": {"id": p.stem, "xml_url": p.as_uri()}, "why": "local JATS XML supplied",
                 "licence": None}]
    if ext in HTML_EXT or head.lstrip()[:15].lower().startswith((b"<!doctype html", b"<html")):
        return [{"route": "blog_html", "args": {"url": p.as_uri()}, "why": "local HTML supplied", "licence": None}]
    return [{"route": "document", "args": {"path": path}, "why": f"local {ext or 'file'} read by its structure",
             "licence": None}]


def _openalex_pdf_cands(doi: str) -> list:
    """Open-access PDF copies OpenAlex knows for a DOI (repository or publisher), best first."""
    from .resolve import openalex_by_doi
    w = openalex_by_doi(doi) or {}
    out, seen = [], set()
    for loc in [w.get("best_oa_location") or {}] + (w.get("locations") or []):
        u = loc.get("pdf_url")
        if u and u not in seen:
            seen.add(u)
            out.append({"route": "pdf_vlm", "args": {"url": u},
                        "why": f"open-access PDF listed by OpenAlex ({(loc.get('source') or {}).get('display_name') or 'repository'}, "
                               f"version: {loc.get('version') or 'unknown'})", "licence": loc.get("license")})
    return out[:3]


def europepmc(query: str) -> dict | None:
    res = epmc_search(query)
    return next((x for x in res if x.get("pmcid")), res[0] if res else None)


def arxiv_html_exists(aid: str) -> bool:
    try:
        _, meta = http_get(f"https://arxiv.org/html/{aid}", ttl_days=30)
        return meta["status"] == 200
    except RuntimeError:
        return False


def _arxiv_cands(aid: str, why_extra: str = "") -> tuple[list, list]:
    """Candidates for one pinned arXiv version: LaTeXML HTML, then the same version's PDF."""
    cands, notes = [], []
    try:
        vid = arxiv_version(aid)
    except (RuntimeError, AttributeError):
        vid = aid
        notes.append(f"arXiv version of {aid} not resolved; unpinned")
    if arxiv_html_exists(vid):
        cands.append({"route": "arxiv_html", "args": {"id": vid},
                      "why": "arXiv LaTeXML HTML: author TeX for every equation, original figure files" + why_extra,
                      "licence": None, "edition": vid})
    else:
        notes.append(f"no arXiv HTML for {vid} (older or failed LaTeXML build)")
    cands.append({"route": "pdf_vlm", "args": {"url": f"https://arxiv.org/pdf/{vid}"},
                  "why": "fallback: arXiv PDF of the same version" + why_extra, "licence": None, "edition": vid})
    notes.append("arXiv licence not checked by the API; record it from the abstract page before ingestion")
    return cands, notes


def _epmc_cands(r: dict, why_extra: str = "") -> list:
    """Europe PMC hit → JATS (pinned PMC OA version, or preprint full text) and matching PDF."""
    from .sources import pmc_versions
    out = []
    if r.get("pmcid") and r.get("isOpenAccess") == "Y":
        vers = pmc_versions(r["pmcid"])
        v = vers[-1] if vers else None
        ed = f"{r['pmcid']}.{v}" if v else None
        out.append({"route": "jats", "args": {"id": r["pmcid"], "version": v},
                    "why": "PMC open-access JATS: structured text, TeX/MathML, original figure files" + why_extra,
                    "licence": r.get("license"), "edition": ed})
        out.append({"route": "pdf_vlm", "args": {"pmc_pdf": r["pmcid"], "version": v},
                    "why": "fallback: PMC open-access PDF of the same version" + why_extra,
                    "licence": r.get("license"), "edition": ed})
    elif r.get("source") == "PPR" and r.get("inEPMC") == "Y":
        out.append({"route": "jats", "args": {"id": r["id"]},
                    "why": "Europe PMC preprint full text (JATS)" + why_extra, "licence": r.get("license")})
    return out


def plan(ref: str) -> dict:
    """Return {"input", "ids", "candidates": [{"route", "args", "why", "licence", "edition"}], "notes"}."""
    c = classify(ref)
    ids, cands, notes = {c["kind"]: c["value"]}, [], []
    if c["kind"] in ("doi", "pmid", "pmcid"):
        q = {"doi": f'DOI:"{c["value"]}"', "pmid": f"EXT_ID:{c['value']} AND SRC:MED",
             "pmcid": f"PMCID:{c['value']}"}[c["kind"]]
        r = europepmc(q)
        if r:
            ids.update({k: v for k, v in (("pmcid", r.get("pmcid")), ("doi", r.get("doi")),
                                          ("pmid", r.get("pmid"))) if v})
            cands += _epmc_cands(r)
            if r.get("pmcid") and r.get("isOpenAccess") != "Y":
                notes.append(f"{r['pmcid']} is in PMC but not open access: no reuse basis from PMC")
    if c["kind"] == "arxiv":
        cc, nn = _arxiv_cands(c["value"] + (c.get("version") or ""))
        cands += cc
        notes += nn
    if c["kind"] == "doi" and not cands:
        # No open full text for this DOI: a registered preprint is a different edition, used only
        # as a labelled substitute (its text is attributed to the preprint version).
        for pdoi in crossref_preprints(c["value"]):
            extra = f" — PREPRINT edition {pdoi} of the requested {c['value']}"
            if pdoi.startswith("10.48550/arxiv."):
                cc, nn = _arxiv_cands(pdoi.split("arxiv.", 1)[1], extra)
                cands += cc
                notes += nn
            else:
                pr = europepmc(f'DOI:"{pdoi}"')
                if pr:
                    cands += _epmc_cands(pr, extra)
            if cands:
                notes.append(f"no open full text for {c['value']}; using its registered preprint {pdoi}")
                break
    if c["kind"] == "doi" and not cands:
        cands += _openalex_pdf_cands(c["value"])
    if c["kind"] == "url":
        cands.append({"route": "blog_html", "args": {"url": c["value"]}, "why": "web article HTML", "licence": None})
        cands.append({"route": "pdf_vlm", "args": {"url": c["value"]}, "why": "fallback: the URL may serve a PDF",
                      "licence": None})
    if c["kind"] in ("pdf_url",):
        cands.append({"route": "pdf_vlm", "args": {"url": c["value"]}, "why": "PDF supplied", "licence": None})
    if c["kind"] == "file":
        cands += file_cands(c["value"])
    if c["kind"] == "doi" and not cands:
        notes.append("no open structured source or preprint found for this DOI; supply a PDF "
                     "(publisher PDF access is not automated)")
    return {"input": ref, "ids": ids, "candidates": cands, "notes": notes}
