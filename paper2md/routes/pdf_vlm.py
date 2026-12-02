"""PDF → Doc via page-image transcription by a cheap vision model, then a math check pass.

Fallback route for sources with no structured full text. The PDF text layer is sent as a
spelling hint; math and layout come from the page image.
"""
from __future__ import annotations

import concurrent.futures as cf
import re
import time

import fitz  # PyMuPDF

from .. import llm
from ..model import Doc, Ref, cite_token
from ..util import http_get, sha256_bytes, ws

PROMPT = """Transcribe this page of a scientific article into Markdown. This is a faithful transcription, not a summary.

Rules:
- Reproduce every word of the scientific text verbatim. Do not paraphrase, correct, or omit. The PDF text layer below is supplied only as a spelling reference; it may have broken math and wrong reading order. Follow the IMAGE for reading order and mathematics.
- Mathematics: inline as $...$, display equations as $$ on their own lines. For a numbered display equation put \\tag{N} inside it, using the printed number. Transcribe symbols exactly (bold vectors as \\mathbf{}, calligraphic as \\mathcal{}, blackboard as \\mathbb{}, bars/hats/tildes, all sub- and superscripts). Multi-line aligned displays use \\begin{aligned}...\\end{aligned}.
- Headings: ## for sections, ### for subsections, #### below that. Keep the printed wording and the printed section number exactly as printed (e.g. ## 2.1 Basic notations, ## Appendix A Proofs). Do not add numbers that are not printed.\n- Title page: the article title as a single # heading; omit author names, affiliations, e-mail addresses, dates, journal banners and licence lines (they are captured as metadata).
- Citations: keep in-text markers as printed, e.g. [12], [3, 5–7], (Smith et al., 2020). Superscript citation numbers (e.g. a raised ¹⁰⁻¹² after a word) are citations: write them as [10–12]. Never turn a citation into a footnote.
- Footnotes: only for footnotes whose text is printed on this page: [^N] at the call site and "[^N]: text" at the end. Never invent a footnote definition.
- Author affiliation markers on the title page: omit them.
- Figures: for each figure write a line <<FIGURE label>> using the label exactly as printed (e.g. <<FIGURE Figure 3>>, <<FIGURE Supplementary Figure 3>>, <<FIGURE Extended Data Fig. 2>>), followed by its caption verbatim as a paragraph beginning with that printed label in bold (e.g. **Supplementary Figure 3:**). Do not describe image content. Text drawn inside the figure artwork is not transcribed.
- Tables: Markdown pipe tables with all cells; caption as a paragraph beginning with the printed label in bold (e.g. **Table 2:**, **Supplementary Table 1:**).
- Algorithms/pseudocode: a fenced code block preserving line labels.
- Omit running headers/footers, page numbers, line numbers and arXiv side-stamps.
- If the page begins in the middle of a paragraph continued from the previous page, start your output with <<CONT>>.
- Bibliography pages: one reference per paragraph, verbatim, starting with its printed label (e.g. [12]).
Output only the Markdown."""

VERIFY_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["items"],
    "properties": {"items": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["index", "verdict", "issue", "corrected_latex"],
        "properties": {"index": {"type": "integer"}, "verdict": {"type": "string", "enum": ["match", "mismatch", "not_on_page"]},
                       "issue": {"type": "string"}, "corrected_latex": {"type": "string"}}}}}}

VERIFY_PROMPT = """You are checking LaTeX transcriptions of the display equations on this page image.
For each numbered item below, compare the LaTeX (as it would render) to the printed equation on the page.
verdict = "match" only if every symbol, sub/superscript, operator, sign, bracket and equation number agrees.
Ignore purely presentational differences (spacing, \\left/\\right sizing, \\displaystyle, line breaks, \\mathbf vs \\boldsymbol for the same bold symbol).
For "mismatch", describe the concrete difference in "issue" and give the fully corrected LaTeX (with \\tag if numbered) in "corrected_latex"; otherwise leave both empty strings.

Items:
"""


# A numbered bibliography entry: "[12] Surname, I." / "12. Surname, I." / "3. The UniProt…", with a year.
REFLIKE = re.compile(r"^\s*(?:\[\d+\]|\d+\\?\.)\s+(?:[A-Z][\w'’\-]+(?:\s[A-Z][\w'’\-]+)?,?\s+(?:[A-Z]\.|[A-Z][a-z]+)|The\s)"
                     r"[^\n]*?\b(?:19|20)\d{2}", re.M)


class PdfVlmConverter:
    LOC_KIND = "pdf"

    def __init__(self, pdf_url: str, assets_dir, key_prefix: str, model: str = llm.CHEAP_VISION,
                 verify_model: str | None = llm.CHEAP_VISION, escalate_model: str | None = llm.STRONG,
                 dpi: int = 150, max_pages: int | None = None, meta: dict | None = None,
                 local_math: bool = True):
        self.url, self.assets_dir, self.kp = pdf_url, assets_dir, key_prefix
        self.model, self.verify_model, self.escalate_model = model, verify_model, escalate_model
        self.dpi, self.max_pages = dpi, max_pages
        self.meta = meta or {}
        self.local_math = local_math
        self.cost = {"transcribe": 0.0, "verify": 0.0, "escalate": 0.0, "figure_check": 0.0}

    def page_png(self, page) -> bytes:
        return page.get_pixmap(dpi=self.dpi).tobytes("png")

    def transcribe(self, i, page) -> str:
        png = self.page_png(page)
        hint = page.get_text("text")[:6000]
        out = llm.chat(self.model, [{"role": "user", "content": [
            {"type": "text", "text": PROMPT + "\n\nPDF text layer (hint only):\n<<<\n" + hint + "\n>>>"},
            llm.image_part(png)]}], max_tokens=8000, tag=f"pdf-transcribe p{i+1}")
        self.cost["transcribe"] += out.get("cost") or 0
        if out.get("finish") == "length":
            self.doc.notes.append(f"page {i+1}: transcription hit the output limit (possible truncation)")
        return out["text"]

    def verify_page(self, i, page, eqs: list[dict]):
        if not eqs:
            return []
        listing = "\n".join(f"[{k}] {e['tex']}" + (f"  (printed number {e['tag']})" if e['tag'] else "")
                            for k, e in enumerate(eqs))
        res, out = llm.chat_json(self.verify_model, [{"role": "user", "content": [
            {"type": "text", "text": VERIFY_PROMPT + listing}, llm.image_part(self.page_png(page))]}],
            VERIFY_SCHEMA, max_tokens=12000, tag=f"pdf-verify p{i+1}")
        self.cost["verify"] += out.get("cost") or 0
        return res["items"]

    def escalate(self, i, page, eq: dict, issue: str) -> str:
        png = page.get_pixmap(dpi=220).tobytes("png")
        q = ("A cheaper model transcribed one display equation from this page as:\n" + eq["tex"] +
             (f"\n(printed number {eq['tag']})" if eq["tag"] else "") +
             f"\nA checker reported: {issue}\nReturn ONLY the exact LaTeX for that printed equation"
             " (no $$ delimiters; include \\tag{N} if numbered). Transcribe what is printed; do not fix the author's math.")
        out = llm.chat(self.escalate_model, [{"role": "user", "content": [{"type": "text", "text": q},
                                                                          llm.image_part(png)]}],
                       max_tokens=2000, tag=f"pdf-escalate p{i+1}")
        self.cost["escalate"] += out.get("cost") or 0
        t = out["text"].strip().strip("`").strip()
        t = re.sub(r"^\$\$|\$\$$", "", t).strip()
        return re.sub(r"^latex\s*", "", t)

    # ---------- markdown → blocks ----------
    # ---------- hyphenation: decisions backed by the PDF text layer ----------
    def build_lexicon(self, pages):
        """Word counts from the text layer: unbroken words, and words hyphenated mid-line."""
        import collections
        self.words, self.hyph_words = collections.Counter(), collections.Counter()
        self.line_breaks = []           # (page, left, right) for every line-end hyphen in the layer
        for pi, page in enumerate(pages):
            for b in page.get_text("dict")["blocks"]:
                lines = ["".join(sp["text"] for sp in ln["spans"]) for ln in b.get("lines", [])]
                for li, t in enumerate(lines):
                    for w in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", t):
                        (self.hyph_words if "-" in w else self.words)[w.lower()] += 1
                    m = re.search(r"([A-Za-z]+)[-\u00ad]\s*$", t)
                    if m and li + 1 < len(lines):
                        r = re.match(r"\s*([A-Za-z]+)", lines[li + 1])
                        if r:
                            self.line_breaks.append((pi + 1, m.group(1), r.group(1)))

    def hyphen_decision(self, left: str, right: str) -> tuple[bool, str]:
        """Join a word broken by a hyphen at a line/page end? Returns (join, evidence).
        Text-layer evidence decides; without it, a capitalised/numeric continuation keeps the
        hyphen and a lowercase one is joined, both marked unverified."""
        joined, hyph = (left + right).lower(), (left + "-" + right).lower()
        nj, nh = self.words.get(joined, 0), self.hyph_words.get(hyph, 0)
        if nj or nh:
            return nj >= nh, f"text layer: '{joined}' unbroken {nj}x, '{hyph}' hyphenated mid-line {nh}x"
        if not right[:1].islower():
            return False, "no text-layer evidence; capitalised continuation kept as compound (unverified)"
        return True, "no text-layer evidence; default join of a lowercase continuation (unverified)"

    def audit_line_hyphens(self, page_no: int, md: str) -> str:
        """Check the model's handling of each line-end hyphen on this page against the evidence."""
        for pno, left, right in self.line_breaks:
            if pno != page_no:
                continue
            join, ev = self.hyphen_decision(left, right)
            j, h = left + right, left + "-" + right
            has_j, has_h = j in md, h in md
            loc = {"kind": "pdf", "sha256": self.sha, "pages": [page_no]}
            if join and has_h and not has_j and "unverified" not in ev:
                md = md.replace(h, j, 1)
                self.doc.change("line-end hyphen joined (model kept it)", h, j, loc, evidence=ev)
            elif not join and has_j and not has_h:
                md = md.replace(j, h, 1)
                self.doc.change("line-end hyphen restored (model joined it)", j, h, loc, evidence=ev)
            elif has_j or has_h:
                self.doc.change("line-end hyphen " + ("joined" if has_j else "kept"), h, j if has_j else h, loc,
                                evidence=ev, action="model output agrees" if has_j == join else
                                "model output kept: evidence unverified")
        return md

    # ---------- markdown → blocks ----------
    def parse_pages(self, pages_md: list[str]):
        """Join pages; a paragraph continued across a page break carries an inline page mark
        (\x07N\x07) so its block records every page it spans."""
        text = ""
        for k, md in enumerate(pages_md):
            md = md.strip()
            md = re.sub(r"^```(?:markdown)?\s*|\s*```$", "", md)
            md = self.audit_line_hyphens(k + 1, md)
            if md.startswith("<<CONT>>"):
                rest = md[len("<<CONT>>"):]
                # an empty continuation, or one that starts a new block (caption, table, heading,
                # display math, figure), is not a paragraph continued from the previous page
                if re.match(r"[ \t]*\n[ \t]*\n", rest) or re.match(r"\s*(\*\*(Table|Figure|Fig\.)|<<FIGURE|#|\||\$\$|```)", rest):
                    self.doc.change("page-start continuation marker ignored (no running text follows)",
                                    "<<CONT>>", "", {"kind": "pdf", "sha256": self.sha, "pages": [k + 1]})
                    md = rest.strip()
            if md.startswith("<<CONT>>"):
                md = md[len("<<CONT>>"):].lstrip()
                text = text.rstrip()
                mark = f"\x07{k + 1}\x07"
                lm, rm = re.search(r"([A-Za-z]+)-$", text), re.match(r"([A-Za-z]+)", md)
                if lm and rm:
                    join, ev = self.hyphen_decision(lm.group(1), rm.group(1))
                    h = lm.group(1) + "-" + rm.group(1)
                    self.doc.change("page-break hyphen " + ("joined" if join else "kept"), h,
                                    lm.group(1) + rm.group(1) if join else h,
                                    {"kind": "pdf", "sha256": self.sha, "pages": [k, k + 1]}, evidence=ev)
                    text = (text[:-1] if join else text) + mark + md
                else:
                    text += " " + mark + md
            else:
                text += f"\n\n<<PAGE {k+1}>>\n\n" + md
        return text


    def to_blocks(self, text: str):
        in_refs = False
        page = 1
        chunks = re.split(r"\n\s*\n", text)
        i = 0
        while i < len(chunks):
            c = chunks[i].strip()
            i += 1
            if not c:
                continue
            m = re.match(r"<<PAGE (\d+)>>", c)
            if m:
                page = int(m.group(1))
                continue
            if c.startswith("$$") and not c.rstrip().endswith("$$"):
                while i < len(chunks) and not c.rstrip().endswith("$$"):
                    c += "\n" + chunks[i]
                    i += 1
            pages = [page]
            for pm in re.finditer(r"\x07(\d+)\x07", c):
                page = int(pm.group(1))
                pages.append(page)
            c = re.sub(r"\x07\d+\x07", "", c).strip()
            if not c:
                continue
            self.doc.cur_loc = {"kind": self.LOC_KIND, "sha256": self.sha, "pages": sorted(set(pages))}
            page0 = pages[0]
            if c.startswith("#"):
                lvl = len(c) - len(c.lstrip("#"))
                title = c.lstrip("#").strip()
                in_refs = bool(re.match(r"(references|bibliography|literature cited)\b", title.lower()))
                if not in_refs:
                    num = re.match(r"(?:Appendix\s+)?((?:\d+|[A-Z])(?:\.\d+)*)\.?\s+\S", title)
                    level = max(2, min(lvl, 5))
                    if num and lvl > 1:       # the printed number fixes the depth: 4 → ##, 4.2 → ###
                        level = min(5, 2 + num.group(1).count("."))
                    self.doc.add("heading", level=level, text=title, page=page0, printed_level=lvl)
                continue
            first = re.match(r"^\s*\[?(\d+)\\?[\].]\s+", c)
            if not in_refs and REFLIKE.match(c):
                nxt = next((x.strip() for x in chunks[i:] if x.strip() and not x.strip().startswith("<<PAGE")), "")
                if REFLIKE.match(nxt) or len(REFLIKE.findall(c)) >= 2:
                    in_refs = True    # a bibliography printed without a heading (e.g. Nature articles)
                    self.doc.change("bibliography detected without a heading", c[:80], "references",
                                    dict(self.doc.cur_loc), evidence="consecutive numbered author–year entries")
            if not in_refs and self.doc.refs and first and f"r{int(first.group(1)) - 1}" in self.doc.refs \
                    and f"r{first.group(1)}" not in self.doc.refs:
                in_refs = True   # bibliography continues after back-matter headings on the same page
            if in_refs and not re.match(r"^\s*\[?\d+\\?[\].]\s+", c) and not any(k.startswith("r") for k in self.doc.refs):
                key = f"a{len(self.doc.refs) + 1}"       # unnumbered (author-year) bibliography
                self.doc.refs[key] = Ref(key, ws(c), {}, _ids(c), loc=dict(self.doc.cur_loc))
                continue
            if in_refs:
                for line in c.split("\n"):
                    mm = re.match(r"^\s*\[?(\d+)\\?[\].]\s+(.*)", line)
                    if mm:
                        key = f"r{mm.group(1)}"
                        nums = [int(k[1:]) for k in self.doc.refs if re.fullmatch(r"r\d+", k)]
                        if key in self.doc.refs and nums and mm.group(1) == "1":
                            # a Markdown list renumbered every entry "1.": the printed number continues the sequence
                            key = f"r{max(nums) + 1}"
                            self.doc.change("reference number restored from sequence", line[:60], key,
                                            dict(self.doc.cur_loc), evidence="transcription emitted '1.' for every entry")
                        self.doc.refs[key] = Ref(key, ws(mm.group(2)), {}, _ids(mm.group(2)), loc=dict(self.doc.cur_loc))
                    elif self.doc.refs and line.strip():
                        last = list(self.doc.refs.values())[-1]
                        last.raw = ws(last.raw + " " + line)
                        last.ids.update({k: v for k, v in _ids(last.raw).items() if k not in last.ids})
                continue
            if c.startswith("$$"):
                tex = c.strip()[2:-2].strip()
                tag = ""
                mt = re.search(r"\\tag\{([^}]*)\}", tex)
                if mt:
                    tag, tex = mt.group(1), tex.replace(mt.group(0), "").strip()
                self.doc.add("math", tex=tex, tag=tag, page=page0)
                continue
            mf = re.match(r"<<FIGURE\s*([^>]*)>>\s*(.*)", c, re.S)
            if mf:
                cap = mf.group(2).strip()
                if not cap and i < len(chunks) and re.match(
                        r"\*{0,2}(?:Supplementary |Extended Data )?(?:Figure|Fig\.?)\s*S?\d+", chunks[i].strip(), re.I):
                    cap = chunks[i].strip()
                    i += 1
                label = mf.group(1).strip()
                lm = re.match(r"\*{0,2}((?:Supplementary |Extended Data )?(?:Figure|Fig\.?)\s*S?\d+[A-Za-z]?)\s*[:.|]?\*{0,2}[:.|]?\s*", cap, re.I)
                if lm and not label:
                    label = lm.group(1)
                if lm and re.sub(r"\W", "", lm.group(1)).lower() == re.sub(r"\W", "", label).lower():
                    cap = cap[lm.end():]
                cap = re.sub(r"^\*\*[^*]+[:.]\*\*\s*", "", cap)
                self.doc.add("figure", images=[], label=label, caption=self.cites(cap), page=page0)
                self.doc.notes.append(f"{label} (p{page}): artwork not yet cropped")
                continue
            if c.startswith("|"):
                self.doc.add("table", md=c, label="", caption="", page=page0)
                continue
            if c.startswith("```"):
                self.doc.add("code", text=re.sub(r"^```\w*\n?|\n?```$", "", c), page=page0)
                continue
            if re.match(r"^\[\^\w+\]:", c):
                for fm in re.finditer(r"^\[\^(\w+)\]:\s*(.+)$", c, re.M):
                    self.doc.footnotes[fm.group(1)] = self.cites(fm.group(2))
                continue
            if re.match(r"^\s*([-*]|\d+\.)\s", c):
                items = [re.sub(r"^\s*([-*]|\d+\.)\s+", "", l) for l in c.split("\n") if l.strip()]
                self.doc.add("list", ordered=bool(re.match(r"^\s*\d+\.", c)), items=[self.cites(x) for x in items], page=page0)
                continue
            self.doc.add("para", text=self.cites(ws(c)), page=page0)

    cite_orig: dict = {}

    def cites(self, s: str) -> str:
        """Numeric bracket citations outside math → tokens (ranges expanded)."""
        parts = re.split(r"(\$\$.*?\$\$|\$[^$]+\$)", s)
        for k in range(0, len(parts), 2):
            def rep(m):
                keys = []
                for piece in re.split(r"\s*,\s*", m.group(1)):
                    r = re.match(r"(\d+)\s*[–-]\s*(\d+)$", piece)
                    if r and int(r.group(2)) - int(r.group(1)) < 40:
                        keys += [f"r{n}" for n in range(int(r.group(1)), int(r.group(2)) + 1)]
                    elif piece.isdigit():
                        keys.append(f"r{piece}")
                    else:
                        return m.group(0)
                tok = cite_token(keys)
                self.cite_orig[tok] = m.group(0)
                return tok
            parts[k] = re.sub(r"\[(\d+(?:\s*[–,-]\s*\d+)*)\]", rep, parts[k])
            parts[k] = re.sub(r"<sup>(\d+(?:\s*[–,-]\s*\d+)*)</sup>", rep, parts[k])
        return "".join(parts)

    # ---------- tables ----------
    def tables(self, pages):
        from ..table_vision import vision_table
        from ..tables import to_pipe, validate
        bl = self.doc.blocks
        cap_re = re.compile(r"^\*\*((?:Supplementary |Supporting |Extended Data )?Table\s*S?\d+[A-Za-z]?)[:.|]?\*\*[:.|]?\s*(.*)", re.S | re.I)
        for i, b in enumerate(bl):
            if b["type"] != "table":
                continue
            for j in (i - 1, i + 1):          # caption paragraph printed next to the table
                if 0 <= j < len(bl) and bl[j]["type"] == "para" and not b.get("label"):
                    m = cap_re.match(bl[j]["text"])
                    if m:
                        b["label"], b["caption"] = m.group(1), m.group(2)
                        bl[j]["merged_into_table"] = True
        self.doc.blocks = bl = [b for b in bl if not b.get("merged_into_table")]
        for b in bl:
            if b["type"] != "table":
                continue
            what = b.get("label") or "the table"
            png = pages[b["page"] - 1].get_pixmap(dpi=200).tobytes("png")
            try:
                v = vision_table(png, what, hint=b.get("md", ""))
            except (ValueError, KeyError, RuntimeError) as e:
                self.doc.notes.append(f"{what}: grid transcription failed ({type(e).__name__}); page transcription kept")
                continue
            self.cost["tables"] = self.cost.get("tables", 0) + v["cost"]
            if not v["rows"]:
                continue
            md, notes = to_pipe(v["rows"])
            errs = validate(v["rows"], md)
            self.doc.change("table re-transcribed as a cell grid from the page image", b.get("md"), md,
                            b.get("loc"), status=v["status"], issues=v["issues"], layout=notes, errors=errs)
            b.update(md=md, grid=v["rows"], grid_status=v["status"])
            if errs:
                b["table_errors"] = errs
            if v["status"].startswith("needs_final_check"):
                b["needs_final_check"] = True
                self.doc.notes.append(f"{what}: table checker corrected the transcription — final check")

    # ---------- display equations: local OCR protocol on Docling formula crops ----------
    def local_equations(self, body: bytes, n: int):
        import difflib
        from ..equations import pdf_crops, protocol, tokens
        from ..figures import docling_layout
        crops = pdf_crops(body, docling_layout(body), max_page=n)
        res = protocol({k: v["png"] for k, v in crops.items()})
        maths = [b for b in self.doc.blocks if b["type"] == "math"]
        pairs = []
        for cid, c in crops.items():
            r = res[cid]
            cands = [tokens(t) for t in [r.get("tex"), *r["candidates"].values()] if isinstance(t, str) and t]
            for bi, b in enumerate(maths):
                if c["page"] not in (b.get("loc") or {}).get("pages", [b.get("page")]):
                    continue
                bt = tokens(b["tex"])
                sim = max((difflib.SequenceMatcher(None, bt, ct, autojunk=False).ratio() for ct in cands), default=0)
                if c["eqno"] and b.get("tag") == c["eqno"]:
                    sim += 0.3
                pairs.append((sim, cid, bi))
        used_c, used_b = set(), set()
        for sim, cid, bi in sorted(pairs, reverse=True):
            # a crop is used only when it is clearly this equation (wrong/partial boxes are common)
            if sim < 0.75 or cid in used_c or bi in used_b:
                continue
            used_c.add(cid)
            used_b.add(bi)
            b, r, c = maths[bi], res[cid], crops[cid]
            b["eq_ocr"] = {"status": r["status"], "candidates": r["candidates"], "match_similarity": round(sim, 3),
                           "page_transcription": b["tex"],
                           "crop": {"page": c["page"], "rect_pt_top_left": c["rect"], "dpi": 300,
                                    "sha256": c["sha256"], "printed_number": c["eqno"]}}
            if r["needs_final_check"]:
                # provisional text stays the page transcription; all readings go to the final check
                b["eq_ocr"]["provisional"] = "page transcription kept"
            elif r.get("tex") and r["tex"] != b["tex"]:
                self.doc.change("display equation from the local OCR protocol", b["tex"], r["tex"], b.get("loc"),
                                status=r["status"], crop_sha256=c["sha256"])
                b["tex_vlm"], b["tex"] = b["tex"], r["tex"]
            if c["eqno"] and not b.get("tag"):
                b["tag"] = c["eqno"]
                self.doc.change("equation number from the printed page", "", c["eqno"], b.get("loc"))
            if r["needs_final_check"]:
                b["needs_final_check"] = True
        import collections
        st = collections.Counter(b["eq_ocr"]["status"].split(":")[0] if "needs" in b["eq_ocr"]["status"]
                                 else b["eq_ocr"]["status"] for b in maths if b.get("eq_ocr"))
        self.doc.inventory["equation_ocr"] = {
            "formula_crops": len(crops), "matched": len(used_b), "display_equations": len(maths),
            "statuses": dict(st),
            "crops_without_equation": [{"id": k, "page": crops[k]["page"], "status": res[k]["status"]}
                                       for k in crops if k not in used_c][:20]}
        if len(crops) - len(used_c):
            self.doc.notes.append(f"{len(crops) - len(used_c)} formula region(s) matched no transcribed display "
                                  "equation (possible omission or inline formula) — see inventory.equation_ocr")
        n_flag = sum(1 for b in maths if b.get("needs_final_check"))
        if n_flag:
            self.doc.notes.append(f"{n_flag} display equation(s) flagged for the final check (OCR models disagree)")

    # ---------- author–year citations ----------
    def _ay_index(self):
        """(surname, year+suffix) → ref keys, from the printed bibliography strings."""
        import unicodedata
        def fold(x):
            return unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode().lower()
        idx = {}
        for k, r in self.doc.refs.items():
            ym = re.search(r"\b((?:19|20)\d{2})([a-z]?)\b", r.raw)
            if not ym:
                continue
            head = r.raw[:ym.start()] or r.raw[:80]
            for w in re.findall(r"[A-Z][A-Za-z\u00C0-\u024F'’\-]+", head):
                idx.setdefault((fold(w), ym.group(1) + ym.group(2)), set()).add(k)
                idx.setdefault((fold(w), ym.group(1)), set()).add(k)
        return idx, fold

    def _ay_lookup(self, idx, fold, names: str, year: str):
        sur = re.findall(r"[A-Z][A-Za-z\u00C0-\u024F'’\-]+", names)
        sur = [x for x in sur if x not in ("And", "See", "e.g", "Eg", "Cf")]
        if not sur:
            return None
        hits = idx.get((fold(sur[0]), year))
        if hits and len(sur) > 1:                       # "Smith and Jones": both must appear
            both = hits & idx.get((fold(sur[1]), year), set())
            hits = both or hits
        return next(iter(hits)) if hits and len(hits) == 1 else None

    def author_year_citations(self):
        """(Surname et al., 2020; Other 2021) and Surname et al. (2020) → tokens, when every
        piece matches exactly one bibliography entry by surname and year; otherwise left as
        printed and recorded as an unresolved occurrence."""
        if not self.doc.refs or all(re.fullmatch(r"r\d+", k) for k in self.doc.refs):
            return
        idx, fold = self._ay_index()
        Y = r"(?:19|20)\d{2}[a-z]?"
        piece = re.compile(r"^\s*(?:e\.g\.,?|see|cf\.)?\s*([A-Z][^;()]*?)[,\s]+(" + Y + r"(?:\s*,\s*" + Y + r")*)\s*$")

        def paren(m):
            keys, unresolved = [], False
            for pc in m.group(1).split(";"):
                pm = piece.match(pc)
                if not pm:
                    return m.group(0)                    # not a citation group
                for yr in re.findall(Y, pm.group(2)):
                    k = self._ay_lookup(idx, fold, pm.group(1), yr)
                    if k:
                        keys.append(k)
                    else:
                        unresolved = True
            if unresolved or not keys:
                self.doc.cite(m.group(0), keys, status="unresolved")
                return m.group(0)
            self.doc.cite(m.group(0), keys)
            return cite_token(keys)

        def narrative(m):
            k = self._ay_lookup(idx, fold, m.group(1), m.group(2))
            if not k:
                self.doc.cite(m.group(0), [], status="unresolved")
                return m.group(0)
            self.doc.cite(m.group(0), [k])
            return m.group(1) + cite_token([k])

        def apply(s):
            parts = re.split(r"(\$\$.*?\$\$|\$[^$]+\$)", s)
            for i in range(0, len(parts), 2):
                parts[i] = re.sub(r"\(([^()]*?\b" + Y + r")\)", paren, parts[i])
                parts[i] = re.sub(r"\b([A-Z][A-Za-z\u00C0-\u024F'’\-]+(?:\s+(?:et al\.|and|&)(?:\s+[A-Z][A-Za-z\u00C0-\u024F'’\-]+)?)?)\s+\((" + Y + r")\)",
                                  narrative, parts[i])
            return "".join(parts)
        for b in self.doc.blocks:
            self.doc.cur_loc = b.get("loc")
            for f in ("text", "caption"):
                if b.get(f):
                    b[f] = apply(b[f])
            if b.get("items"):
                b["items"] = [apply(x) for x in b["items"]]

    def finish_citations(self):
        """Keep a bracket as a citation only if every number in it is a bibliography entry
        ([0, 255] is a range), record each occurrence, then link author–year citations."""
        reverted = 0

        def fix(m):
            nonlocal reverted
            orig = self.cite_orig.get(m.group(0), m.group(0))
            if all(k in self.doc.refs for k in m.group(1).split("|")):
                self.doc.cite(orig, m.group(1).split("|"))
                return m.group(0)
            reverted += 1
            self.doc.change("bracketed numbers kept as text (not bibliography entries)", m.group(0), orig)
            return orig
        for b in self.doc.blocks:
            self.doc.cur_loc = b.get("loc")
            for f in ("text", "caption"):
                if b.get(f):
                    b[f] = re.sub(r"⟦c:([^⟧]+)⟧", fix, b[f])
            if b.get("items"):
                b["items"] = [re.sub(r"⟦c:([^⟧]+)⟧", fix, x) for x in b["items"]]
        self.doc.cur_loc = {"kind": self.LOC_KIND, "sha256": self.sha, "part": "footnotes"}
        for k, v in list(self.doc.footnotes.items()):
            self.doc.footnotes[k] = re.sub(r"⟦c:([^⟧]+)⟧", fix, v)
        self.author_year_citations()
        if reverted:
            self.doc.notes.append(f"{reverted} bracketed numbers kept as text (not bibliography entries)")

    def convert(self) -> Doc:
        if self.url.startswith("/"):
            body = open(self.url, "rb").read()
            info = {"url": "file://" + self.url, "sha256": sha256_bytes(body)}
        else:
            body, info = http_get(self.url, binary=True, ttl_days=365)
        if body[:4] != b"%PDF":
            raise RuntimeError("not a PDF")
        pdf = fitz.open(stream=body, filetype="pdf")
        n = pdf.page_count if not self.max_pages else min(self.max_pages, pdf.page_count)
        self.sha = info["sha256"]
        self.doc = Doc(route="pdf_vlm",
                       source={"url": info["url"], "sha256": info["sha256"], "retrieved": time.strftime("%Y-%m-%d"),
                               "format": f"PDF, page images at {self.dpi} dpi → {self.model}", "pages": pdf.page_count},
                       meta=dict(self.meta))
        if n < pdf.page_count:
            self.doc.notes.append(f"only first {n} of {pdf.page_count} pages converted (page limit)")
        self.doc.add_source_file("article", info["url"], info["sha256"], "application/pdf",
                                 retrieved=time.strftime("%Y-%m-%d"), parser=f"PdfVlmConverter ({self.model})",
                                 pages=pdf.page_count)
        pages = [pdf.load_page(i) for i in range(n)]
        self.build_lexicon(pages)
        with cf.ThreadPoolExecutor(8) as ex:
            mds = list(ex.map(lambda ip: self.transcribe(*ip), enumerate(pages)))
        self.doc.inventory = {"pages": n, "text_layer_chars": sum(len(p.get_text()) for p in pages)}
        self.cite_orig = getattr(self, "cite_orig", {})
        self.to_blocks(self.parse_pages(mds))
        self.finish_citations()

        # ---- tables: caption attached, cell grid re-transcribed from the page image and checked ----
        self.tables(pages)

        # ---- figure artwork: Docling layout regions → 300 dpi crops from the original PDF ----
        try:
            from ..figures import attach_figures
            self.doc.inventory["figures"] = attach_figures(self.doc, body, self.assets_dir, self.kp)
            self.cost["figure_check"] = self.doc.inventory["figures"]["check_cost"]
        except RuntimeError as e:
            self.doc.notes.append(f"figure cropping unavailable: {e}"[:200])

        # ---- display equations: local two-model OCR, L on disagreement (no API cost) ----
        if self.local_math:
            try:
                self.local_equations(body, n)
            except RuntimeError as e:
                self.doc.notes.append(f"local equation OCR unavailable: {e}"[:200])

        # ---- math verification for equations without a local OCR crop: cheap checker, strong on mismatch ----
        if self.verify_model:
            by_page: dict[int, list[dict]] = {}
            for b in self.doc.blocks:
                if b["type"] == "math" and (not b.get("eq_ocr") or b.get("needs_final_check")):
                    by_page.setdefault(b["page"], []).append(b)
            with cf.ThreadPoolExecutor(8) as ex:
                futs = {ex.submit(self.verify_page, p - 1, pages[p - 1], eqs): p for p, eqs in by_page.items()}
                verdicts = {}
            for f in cf.as_completed(futs):
                try:
                    verdicts[futs[f]] = f.result()
                except (ValueError, KeyError, RuntimeError) as e:
                    self.doc.notes.append(f"page {futs[f]}: equation check failed ({type(e).__name__}); unchecked")
            flagged = []
            for p, eqs in by_page.items():
                for v in verdicts.get(p, []):
                    if 0 <= v["index"] < len(eqs):
                        eqs[v["index"]]["check"] = v["verdict"]
                        if v["verdict"] == "mismatch":
                            eqs[v["index"]]["check_issue"] = v["issue"]
                            flagged.append((p, eqs[v["index"]], v))
            for p, eq, v in flagged:
                eq["tex_before_repair"] = eq["tex"]
                if self.escalate_model:
                    new = self.escalate(p - 1, pages[p - 1], eq, v["issue"])
                    src = "escalated:" + self.escalate_model
                else:
                    new, src = v["corrected_latex"], "checker"
                mt = re.search(r"\\tag\{([^}]*)\}", new)
                if mt:
                    new = new.replace(mt.group(0), "").strip()
                if new and new != eq["tex"]:
                    eq["tex"], eq["repaired_by"] = new, src
            self.doc.inventory["math_checked"] = sum(len(v) for v in by_page.values())
            self.doc.inventory["math_flagged"] = len(flagged)
        self.doc.inventory["llm_cost_usd"] = {k: round(v, 4) for k, v in self.cost.items()}
        return self.doc


def _ids(s: str) -> dict:
    ids = {}
    m = re.search(r"\b(?:arXiv:|arxiv\.org/abs/)\s*(\d{4}\.\d{4,5}|[a-z\-]+/\d{7})", s, re.I)
    if m:
        ids["arxiv"] = m.group(1)
    m = re.search(r"\b10\.\d{4,9}/[^\s,;]+[^\s,;.)]", s)
    if m:
        ids["doi"] = m.group(0)
    return ids
