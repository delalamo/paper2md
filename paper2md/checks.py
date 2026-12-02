"""Deterministic acceptance checks on the rendered Markdown and the Doc it came from."""
from __future__ import annotations

import collections
import difflib
import re

from .model import CITE_RE, Doc
from .texjs import katex_check


def extract_math(md: str) -> list[dict]:
    items = []
    body = re.sub(r"```.*?```", "", md, flags=re.S)
    for m in re.finditer(r"^\$\$\n(.*?)\n\$\$$", body, flags=re.S | re.M):
        items.append({"tex": m.group(1), "display": True})
    rest = re.sub(r"^\$\$\n.*?\n\$\$$", "", body, flags=re.S | re.M)
    rest = re.sub(r"^---\n.*?\n---\n", "", rest, flags=re.S)
    for line in rest.split("\n"):
        line = re.sub(r"`[^`]*`", "", line)
        for m in re.finditer(r"(?<!\\)\$(?!\$)([^$]+?)(?<!\\)\$", line):
            items.append({"tex": m.group(1), "display": False})
    return items


def unbalanced_dollar_lines(md: str) -> list[str]:
    bad = []
    body = re.sub(r"```.*?```", "", md, flags=re.S)
    body = re.sub(r"^\$\$\n.*?\n\$\$$", "", body, flags=re.S | re.M)
    for line in body.split("\n"):
        s = re.sub(r"`[^`]*`", "", line).replace(r"\$", "")
        if s.count("$") % 2:
            bad.append(line[:120])
    return bad


def run_checks(doc: Doc, md: str, renderer) -> dict:
    math = extract_math(md)
    res = katex_check(math)
    failures = [{"tex": m["tex"][:200], "display": m["display"], "error": r["error"][:160]}
                for m, r in zip(math, res) if not r["ok"]]
    tags = [b.get("tag") for b in doc.blocks if b["type"] == "math" and b.get("tag")]
    dup_tags = [t for t, n in collections.Counter(tags).items() if n > 1]
    # citations
    token_keys = [k for b in doc.blocks for f in ("text", "caption", "md", "note")
                  for m in CITE_RE.finditer(b.get(f) or "") for k in m.group(1).split("|")]
    token_keys += [k for b in doc.blocks for it in (b.get("items") or []) + (b.get("lines") or [])
                   for m in CITE_RE.finditer(it) for k in m.group(1).split("|")]
    missing_refs = sorted({k for k in token_keys if k not in doc.refs})
    anchors = set(re.findall(r"\^(" + re.escape(renderer.key) + r"-ref-r\d+)", md))
    links = set(re.findall(r"\[\[#\^(" + re.escape(renderer.key) + r"-ref-r\d+)\|", md))
    statuses = collections.Counter((r.resolution or {}).get("status", "none") for r in doc.refs.values())
    flagged = [{"ref": k, "printed": r.raw[:140], "flags": (r.resolution or {}).get("flags")}
               for k, r in doc.refs.items() if (r.resolution or {}).get("flags")]
    rel = collections.Counter((r.resolution or {}).get("relation") for r in doc.refs.values()
                              if (r.resolution or {}).get("relation"))
    out = {
        "math": {"total": len(math), "display": sum(m["display"] for m in math),
                 "katex_failures": len(failures), "failure_examples": failures[:8],
                 "tagged": len(tags), "duplicate_tags": dup_tags,
                 "unbalanced_dollar_lines": unbalanced_dollar_lines(md)[:8]},
        "citations": {"in_text_keys": len(token_keys), "distinct_cited": len(set(token_keys)),
                      "tokens_without_ref_entry": missing_refs, "dangling_links": sorted(links - anchors),
                      "refs_total": len(doc.refs), "uncited_source_entries": len(renderer.uncited),
                      "resolution": dict(statuses), "relations": dict(rel),
                      "with_doi": sum(1 for r in doc.refs.values() if ((r.resolution or {}).get("chosen") or {}).get("doi")),
                      "with_link": sum(1 for r in doc.refs.values() if ((r.resolution or {}).get("chosen") or {}).get("doi")
                                       or ((r.resolution or {}).get("chosen") or {}).get("url")),
                      "flagged": flagged},
        "leftover_markers": len(re.findall(r"[⟦⟧\x00\x02\x05]", md)),
        "figures": {"blocks": sum(1 for b in doc.blocks if b["type"] == "figure"),
                    "without_artwork": sum(1 for b in doc.blocks if b["type"] == "figure" and not b.get("images"))},
        "inventory": doc.inventory,
    }
    inv = doc.inventory
    cmp_ = {}
    if doc.route == "arxiv_html":
        cmp_["tagged_equations_source_vs_output"] = [inv.get("tagged_equations"), len(tags)]
        cmp_["cite_anchors_source_vs_output_keys"] = [inv.get("cite_anchors"), len(token_keys)]
        cmp_["bib_items_source_vs_refs"] = [inv.get("bib_items"), len(doc.refs)]
    elif doc.route == "jats":
        cmp_["disp_formulas_source_vs_display_output"] = [inv.get("disp_formulas"), sum(m["display"] for m in math)]
        cmp_["inline_formulas_source_vs_inline_output"] = [inv.get("inline_formulas"), sum(not m["display"] for m in math)]
        cmp_["refs_source_vs_output"] = [inv.get("refs"), len(doc.refs)]
        cmp_["bibr_xrefs_source_vs_output_keys(ranges expand)"] = [inv.get("bibr_xrefs"), len(token_keys)]
    elif doc.route == "blog_html":
        cmp_["tex_spans_source_vs_output"] = [inv.get("raw_tex_spans", 0) + inv.get("katex_nodes", 0), len(math)]
        cmp_["d_cite_source_vs_output_groups"] = [inv.get("d_cite"), sum(len(CITE_RE.findall(b.get("text") or ""))
                                                                          for b in doc.blocks)]
    elif doc.route == "pdf_vlm":
        cmp_["text_layer_word_recall"] = doc.inventory.get("text_recall")
    out["source_vs_output"] = cmp_
    return out


# ----------------------------------------------------------- equation comparison vs ground truth
EQUIV = [(r"\\boldsymbol|\\bm\b|\\mathbold", r"\\mathbf"), (r"\\coloneqq", ":="), (r"\\eqqcolon", "=:"),
         (r"\\mid\b|\\vert\b|\\lvert|\\rvert", "|"), (r"\\Vert|\\lVert|\\rVert|\\\|", "‖"),
         (r"\\left|\\right|\\big[lr]?|\\Big[lr]?|\\bigg[lr]?|\\Bigg[lr]?", ""),
         (r"\\displaystyle|\\textstyle|\\nonumber|\\notag", ""), (r"\\[,;:! ]|\\quad|\\qquad|~", ""),
         (r"\\operatorname\*?|\\mathrm|\\text(rm|normal)?|\\mathop", ""), (r"\\dots[cbm]?|\\ldots|\\cdots", "…"),
         (r"\\begin\{(aligned|align\*?|split|gathered|array)\}(\{[^}]*\})?|\\end\{(aligned|align\*?|split|gathered|array)\}", ""),
         (r"&|\\\\", ""), (r"\\tfrac|\\dfrac", r"\\frac"), (r"\\le\b", r"\\leq"), (r"\\ge\b", r"\\geq"),
         (r"\\to\b", r"\\rightarrow"), (r"\\varepsilon", r"\\epsilon"),
         (r"\\bf\b", r"\\mathbf"), (r"\\(?:rm|it|mathit)\b", ""), (r"\\limits|\\nolimits", ""),
         (r"\\parallel", "‖"), (r"\\Big\|", "‖"), (r"\\mathcal\{L\}", "L")]


def tex_tokens(t: str) -> list[str]:
    t = re.sub(r"\\tag\{[^}]*\}", "", t)
    for a, b in EQUIV:
        t = re.sub(a, b, t)
    toks = re.findall(r"\\[A-Za-z]+|[^\s{}]", t)
    return [x for x in toks if x not in (".", ",")]


def compare_equations(gold: Doc, cand: Doc) -> dict:
    g = {b["tag"]: b["tex"] for b in gold.blocks if b["type"] == "math" and b.get("tag")}
    c = {}
    for b in cand.blocks:
        if b["type"] == "math" and b.get("tag"):
            c.setdefault(b["tag"], b)
    rows, exact, sims = [], 0, []
    for tag, gt in g.items():
        cb = c.get(tag)
        if not cb:
            rows.append({"tag": tag, "status": "missing"})
            sims.append(0.0)
            continue
        a, bt = tex_tokens(gt), tex_tokens(cb["tex"])
        sim = difflib.SequenceMatcher(None, a, bt, autojunk=False).ratio()
        sims.append(sim)
        ex = a == bt
        exact += ex
        before = cb.get("tex_before_repair")
        row = {"tag": tag, "status": "exact" if ex else "differs", "sim": round(sim, 3),
               "checker": cb.get("check"), "repaired_by": cb.get("repaired_by")}
        if before:
            b0 = tex_tokens(before)
            row["sim_before_repair"] = round(difflib.SequenceMatcher(None, a, b0, autojunk=False).ratio(), 3)
            row["exact_before_repair"] = a == b0
        if not ex:
            row["gold"], row["cand"] = gt[:220], cb["tex"][:220]
        rows.append(row)
    n = len(g)
    checked = [r for r in rows if r.get("checker")]
    flagged = [r for r in checked if r["checker"] == "mismatch"]
    return {"gold_tagged": n, "found": sum(r["status"] != "missing" for r in rows),
            "exact_after_normalisation": exact, "mean_similarity": round(sum(sims) / max(1, n), 3),
            "checker_flagged": len(flagged),
            "checker_true_positive": sum(1 for r in flagged if r.get("exact_before_repair") is False),
            "checker_missed": sum(1 for r in checked if r["checker"] == "match" and r["status"] == "differs"),
            "repairs_improved": sum(1 for r in flagged if r.get("sim_before_repair") is not None
                                    and r.get("sim", 0) > r["sim_before_repair"]),
            "repairs_worsened": sum(1 for r in flagged if r.get("sim_before_repair") is not None
                                    and r.get("sim", 0) < r["sim_before_repair"]),
            "rows": rows}


def text_recall(doc: Doc, layer_text: str) -> float:
    """Share of PDF text-layer words (excluding math-ish tokens) that appear in the output."""
    def words(s):
        s = re.sub(r"\$[^$]*\$", " ", s)
        return [w.lower() for w in re.findall(r"[A-Za-z]{3,}", s)]
    src = collections.Counter(words(layer_text))
    out_text = " ".join(" ".join(str(b.get(f) or "") for f in ("text", "caption", "md", "note"))
                        + " " + " ".join(b.get("items") or []) + " " + " ".join(b.get("lines") or [])
                        for b in doc.blocks)
    out_text += " " + " ".join(r.raw for r in doc.refs.values())
    out = collections.Counter(words(out_text))
    hit = sum(min(n, out[w]) for w, n in src.items())
    return round(hit / max(1, sum(src.values())), 4)


# ----------------------------------------------------------- completeness of a structured source
def completeness(doc: Doc) -> dict:
    """Is the converted source complete enough to accept, patch from the matching PDF, or reject?

    fatal     → try the next source candidate (e.g. abstract-only XML, failed fetch)
    patchable → fill the named objects from the same edition's PDF (figure artwork, table cells)
    warn      → keep, but the record names the affected objects for review
    """
    probs = []
    words = sum(len((b.get("text") or "").split()) + sum(len(i.split()) for i in b.get("items") or [])
                for b in doc.blocks if b["type"] in ("para", "list"))
    min_words = 300 if doc.route == "blog_html" else 1200
    if words < min_words:
        probs.append({"severity": "fatal", "what": "body text missing or truncated",
                      "detail": f"{words} words of body text (< {min_words})"})
    for b in doc.blocks:
        if b["type"] == "figure" and not b.get("images"):
            probs.append({"severity": "patchable", "what": "figure artwork missing",
                          "label": b.get("label") or "(unlabelled)", "loc": b.get("loc")})
        if b["type"] == "table" and not (b.get("md") or b.get("grid")):
            probs.append({"severity": "patchable", "what": "table cells missing",
                          "label": b.get("label") or "(unlabelled)", "loc": b.get("loc")})
        if b["type"] == "math" and re.search(r"\\text\{\[(formula image|unconverted MathML)", b.get("tex") or ""):
            probs.append({"severity": "patchable", "what": "equation only as image",
                          "label": b.get("tag") or "", "loc": b.get("loc")})
    inv = doc.inventory
    ta = inv.get("text_accounting")
    if ta and (ta["recall"] < 0.98 or ta["scientific_text_in_excluded"]):
        probs.append({"severity": "warn", "what": "source text not fully accounted for",
                      "detail": f"recall {ta['recall']}; missing {ta['most_missing'][:6]}; "
                                f"scientific text excluded: {ta['scientific_text_in_excluded'][:2]}"})
    if inv.get("errors_in_source"):
        probs.append({"severity": "warn", "what": "LaTeXML errors in source",
                      "detail": f"{inv['errors_in_source']} ltx_ERROR nodes; affected text needs PDF check"})
    exp = {"arxiv_html": ("figures", "figure"), "jats": ("figures", "figure")}.get(doc.route)
    if exp and inv.get(exp[0]) is not None:
        got = sum(1 for b in doc.blocks if b["type"] == exp[1])
        if got < inv[exp[0]]:
            probs.append({"severity": "warn", "what": "fewer figure blocks than source figures",
                          "detail": f"{got} of {inv[exp[0]]}"})
    return {"ok": not any(p["severity"] == "fatal" for p in probs), "problems": probs}
