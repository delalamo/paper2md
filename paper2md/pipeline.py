"""One-shot conversion: identifier or file (+ optional supplements) → one Markdown note.

Steps (each recorded in the note's record folder):
  1. plan sources        router.plan: structured source first (arXiv LaTeXML HTML, PMC/Europe PMC JATS),
                         then the same edition's PDF, then open-access PDFs; a local file by its type
  2. convert             the first candidate that converts and passes the completeness check
  3. patch               table images transcribed by vision; figures missing from a structured
                         source cropped from the matching PDF
  4. supplements         discovered ones and the ones supplied, each with a recorded disposition
  5. metadata + key      frontmatter fields; citekey = first-author surname + year unless given
  6. references          every entry resolved (Crossref, arXiv, OpenAlex, ...) and house-formatted
  7. render + record     note, attachments, doc.json (re-renders offline), changes.json, report.json
"""
from __future__ import annotations

import collections
import json
import re
import shutil
import time
from pathlib import Path

from . import llm, record
from .checks import completeness, run_checks, text_recall
from .metadata import citekey, enrich, version_label
from .render import Renderer
from .util import CACHE, http_get, sha256_bytes, write_json

TMP_KEY = "p2mtmp"


def log(msg: str) -> None:
    import sys
    print(f"[paper2md] {msg}", file=sys.stderr, flush=True)


def image_to_pdf(path: str) -> str:
    import fitz
    body = Path(path).read_bytes()
    out = CACHE / "images" / (sha256_bytes(body)[:24] + ".pdf")
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        img = fitz.open(path)
        out.write_bytes(img.convert_to_pdf())
    return str(out)


def pmc_pdf_url(pmcid: str, version: int | None = None) -> str:
    from .sources import pmc_record
    rec = pmc_record(pmcid, version)
    return next(f["url"] for f in rec["files"] if f["role"] == "article_pdf")


def convert_candidate(route: str, args: dict, assets: Path, kp: str):
    if route == "arxiv_html":
        from .routes.arxiv_html import ArxivConverter
        return ArxivConverter(args["id"], assets, kp).convert()
    if route == "jats":
        from .routes.jats import JatsConverter
        return JatsConverter(args["id"], assets, kp, version=args.get("version"), xml_url=args.get("xml_url")).convert()
    if route == "blog_html":
        from .routes.blog import BlogConverter
        return BlogConverter(args["url"], assets, kp).convert()
    if route == "document":
        from .routes.document import DocumentConverter
        return DocumentConverter(args["path"], assets, kp).convert()
    if route == "pdf_vlm":
        from .routes.pdf_vlm import PdfVlmConverter
        if args.get("image"):
            src = image_to_pdf(args["image"])
        else:
            src = args.get("url") or args.get("path") or pmc_pdf_url(args["pmc_pdf"], args.get("version"))
        return PdfVlmConverter(src, assets, kp).convert()
    raise ValueError(route)


def convert_routed(ref: str, assets: Path, kp: str):
    from .router import plan
    pl = plan(ref)
    tried, fallback = [], None
    for cand in pl["candidates"]:
        log(f"trying {cand['route']}: {cand['why']}")
        try:
            doc = convert_candidate(cand["route"], cand["args"], assets, kp)
        except Exception as e:  # record and fall back
            tried.append({"route": cand["route"], "args": cand["args"], "error": f"{type(e).__name__}: {e}"[:300]})
            log(f"  failed: {tried[-1]['error'][:160]}")
            continue
        comp = completeness(doc)
        if not comp["ok"]:
            tried.append({"route": cand["route"], "args": cand["args"], "incomplete": comp["problems"]})
            log(f"  incomplete: {[p['what'] for p in comp['problems'] if p.get('severity') == 'fatal'][:3]}")
            fallback = fallback or (doc, cand, comp)
            continue
        doc.source["routing"] = {"plan": pl, "chosen": cand, "failed_before": tried}
        if cand.get("licence"):
            doc.source["licence"] = cand["licence"]
        return doc, pl
    if fallback:    # nothing better exists (e.g. a short document supplied as a file): keep it, flagged
        doc, cand, comp = fallback
        doc.notes.insert(0, "completeness check not passed: " + "; ".join(
            f"{p['what']} ({p.get('detail', '')})" for p in comp["problems"] if p.get("severity") == "fatal"))
        doc.source["routing"] = {"plan": pl, "chosen": cand, "failed_before": tried, "accepted_incomplete": True}
        return doc, pl
    raise RuntimeError(f"no usable source for {ref}: " + json.dumps(tried or pl["notes"])[:1200])


def patch_tables(doc) -> list:
    """Tables a structured source holds only as an image: cell grid by vision, independently checked."""
    from .table_vision import vision_table
    from .tables import to_pipe, validate
    done = []
    for b in doc.blocks:
        if b["type"] != "table" or b.get("md") or not b.get("image_url"):
            continue
        img, meta = http_get(b["image_url"], binary=True, ttl_days=365)
        v = vision_table(img, b.get("label") or "the table")
        if not v["rows"]:
            continue
        md, notes = to_pipe(v["rows"])
        errs = validate(v["rows"], md)
        b.update(md=md, grid=v["rows"], grid_status=v["status"], needs_final_check=v["status"] != "accepted (checker agrees)")
        doc.add_source_file("table_image", b["image_url"], meta["sha256"], "image", label=b.get("label"))
        doc.change("table transcribed from the source's table image", b["image_url"], md, b.get("loc"),
                   status=v["status"], issues=v["issues"], layout=notes, errors=errs)
        done.append({"label": b.get("label"), "status": v["status"], "cost": round(v["cost"], 4)})
    return done


def patch_from_pdf(doc, assets: Path, kp: str) -> dict:
    out = {"tables": patch_tables(doc) if doc.route not in ("pdf_vlm", "document") else []}
    comp = completeness(doc)
    need = [p for p in comp["problems"] if p["what"] == "figure artwork missing"]
    out.update({"completeness": comp, "patched": None})
    url = doc.source.get("matching_pdf")
    if not need or not url or doc.route == "pdf_vlm":
        return out
    from .figures import attach_figures
    try:
        body, meta = http_get(url, binary=True, ttl_days=365)
        if body[:4] != b"%PDF":
            raise RuntimeError(f"not a PDF ({meta['status']})")
        doc.add_source_file("matching_pdf", url, sha256_bytes(body), "application/pdf",
                            role_note="used only for objects missing from the structured source")
        out["patched"] = attach_figures(doc, body, assets, kp, only_missing=True)
        done = {b.get("label") for b in doc.blocks if b["type"] == "figure" and b.get("images")}
        doc.notes = [n for n in doc.notes if not any(n.startswith(f"{lab}:") for lab in done if lab)]
    except RuntimeError as e:
        out["patched"] = {"error": str(e)[:200]}
    out["completeness_after"] = completeness(doc)
    return out


def supplements(doc, work: Path, assets: Path, kp: str, given: list[str], auto: bool) -> dict:
    """Discovered and supplied supplements → one disposition each. Supplied files of any format are
    converted (PDF route, document route, HTML route); data files are linked, not converted."""
    from . import supplements as S
    if not auto:
        for s in doc.supplements:
            s["disposition"], s["reason"] = "skipped", "automatic supplement download disabled (--no-auto-supplements)"
    for g in given:
        p = Path(g).expanduser()
        url = p.resolve().as_uri() if p.is_file() else g
        doc.supplements.append(S.supp(p.name if p.is_file() else g.rsplit("/", 1)[-1], url))
        doc.supplements[-1]["supplied"] = True
    todo = [s for s in doc.supplements if s.get("disposition") is None]
    if not todo:
        return {"discovered": len(doc.supplements)}

    def convert_file(path, ns, fmt):
        from .router import file_cands
        cand = file_cands(path)[0]
        if cand["route"] == "jats":
            cand["args"]["id"] = ns
        return convert_candidate(cand["route"], cand["args"], assets, f"{kp}-{ns}")
    S.ingest(doc, todo, work, kp, convert_file)
    for s in todo:      # data files travel with the note as attachments
        if s["disposition"] == "linked_data" and s.get("file"):
            name = Path(s["file"]).name
            shutil.copyfile(work / s["file"], assets / name)
    S.data_list_block(doc, doc.supplements)
    disp = collections.Counter(s["disposition"] for s in doc.supplements)
    bad = [s for s in doc.supplements if s["disposition"] in ("unsupported", "unavailable", "too_large")]
    if bad:
        doc.notes.append("supplement(s) not converted: " + ", ".join(f"{s['label']} ({s['disposition']})" for s in bad))
    return {"discovered": len(doc.supplements), "dispositions": dict(disp)}


def rename_prefix(doc, old: str, new: str, src: Path, dst: Path):
    """Assets were written under a temporary prefix before the citekey was known: move them to the
    output attachments folder under the final name and update every reference to them."""
    dst.mkdir(parents=True, exist_ok=True)
    names = {}
    for f in sorted(src.iterdir()) if src.exists() else []:
        if f.is_file():
            n = new + f.name[len(old):] if f.name.startswith(old) else f.name
            names[f.name] = n
            shutil.move(str(f), dst / n)

    def fix(x):
        return names.get(x, x)
    for b in doc.blocks:
        if b.get("images"):
            b["images"] = [fix(i) for i in b["images"]]
        if b.get("items"):
            b["items"] = [re.sub(r"\[\[([^\]|]+)\]\]", lambda m: f"[[{fix(m.group(1))}]]", i) for i in b["items"]]
    for a in doc.assets:
        a["file"] = fix(a.get("file"))


def unique_key(out_dir: Path, k: str, doi: str | None) -> str:
    """ho2020 → ho2020b when out_dir already holds a different paper under that key (same DOI: reuse)."""
    for suffix in [""] + list("bcdefghijklmnopqrstuvwxyz"):
        p = out_dir / f"{k}{suffix}.md"
        if not p.exists():
            return k + suffix
        head = p.read_text(encoding="utf-8", errors="replace")[:3000]
        m = re.search(r"(?m)^doi:\s*['\"]?([^\s'\"]+)", head)
        if doi and m and m.group(1).lower() == doi.lower():
            return k + suffix
    return k


def internal_link_check(md: str) -> list[str]:
    anchors = set(re.findall(r"(?m)\^([\w.-]+)\s*$", md))
    return sorted({m for m in re.findall(r"\[\[#\^([^|\]]+)", md) if m not in anchors})


def convert(ref: str, out_dir: str | Path = ".", *, supplements_in: list[str] = (), key: str | None = None,
            resolve: bool = True, auto_supplements: bool = True) -> dict:
    t0 = time.time()
    out_dir = Path(out_dir).expanduser().resolve()
    work = out_dir / ".paper2md" / f"work-{sha256_bytes(ref.encode())[:12]}"
    if work.exists():
        shutil.rmtree(work)
    assets = work / "attachments"
    assets.mkdir(parents=True, exist_ok=True)
    ledger0 = len(llm.LEDGER)
    doc, pl = convert_routed(ref, assets, TMP_KEY)
    log(f"converted by {doc.route}; patching and supplements")
    patch = patch_from_pdf(doc, assets, TMP_KEY)
    supp = supplements(doc, work, assets, TMP_KEY, list(supplements_in), auto_supplements)
    extra = ""
    if doc.route == "pdf_vlm":
        import fitz
        u = doc.source["url"]
        body = Path(u[len("file://"):]).read_bytes() if u.startswith("file://") else http_get(u, binary=True)[0]
        pdf = fitz.open(stream=body, filetype="pdf")
        full = " ".join(pdf.load_page(i).get_text() for i in range(pdf.page_count))
        doc.inventory["text_recall"] = text_recall(doc, full)
        extra = pdf.load_page(0).get_text()
    meta_how = enrich(doc, pl.get("ids", {}), extra)
    if not doc.meta.get("source_url"):
        u = doc.source.get("url") or ""
        doc.meta["source_url"] = (f"https://doi.org/{doc.meta['doi']}" if u.startswith("file://") and doc.meta.get("doi")
                                  else None if u.startswith("file://") else u)
    k = key or unique_key(out_dir, citekey(doc.meta, Path(ref).stem if Path(ref).expanduser().exists() else ref),
                          doc.meta.get("doi"))
    log(f"citekey {k}; resolving {len(doc.refs)} references")
    res = {}
    if resolve and doc.refs:
        from .resolve import resolve_doc
        res = resolve_doc(doc)
    rename_prefix(doc, TMP_KEY, k, assets, out_dir / "attachments")
    _rekey_blocks(doc, TMP_KEY, k)
    rnd = Renderer(doc, k, version_label(doc))
    md = rnd.render()
    note = out_dir / f"{k}.md"
    note.write_text(md, encoding="utf-8")
    rec = out_dir / ".paper2md" / k
    rec.mkdir(parents=True, exist_ok=True)
    record.save(doc, rec / "doc.json", {"key": k, "version_in_kb": version_label(doc)})
    write_json(rec / "changes.json", {"conversion": doc.changes, "render": rnd.changes, "excluded": doc.excluded})
    md2, _ = record.render_from(rec / "doc.json")
    calls = llm.LEDGER[ledger0:]
    report = {"input": ref, "key": k, "note": str(note), "route": doc.route, "source": doc.source, "meta": doc.meta,
              "metadata": meta_how, "seconds": round(time.time() - t0, 1), "references": res,
              "checks": dict(run_checks(doc, md, rnd), dangling_block_links=internal_link_check(md)),
              "notes": doc.notes, "completeness": patch, "supplements": supp,
              "record": dict(record.record_checks(doc), rerender_identical=md2 == md),
              "llm_calls": len(calls), "llm_cost_usd": round(sum((x.get("cost") or 0) for x in calls), 4)}
    write_json(rec / "report.json", report)
    shutil.rmtree(work, ignore_errors=True)
    return report


def _rekey_blocks(doc, old: str, new: str):
    """Block-level fields that embed the temporary prefix (region labels of PDF crops)."""
    for b in doc.blocks:
        for f in ("region_label", "nav"):
            if isinstance(b.get(f), str):
                b[f] = b[f].replace(old, new)
