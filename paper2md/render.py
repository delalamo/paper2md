"""Doc → Markdown in the paper-note template (Obsidian, `paper-margin` layout).

Template (one block per Markdown paragraph, each followed by its own block anchor):
  frontmatter     citekey, title, authors, publication_date, venue, doi, version_in_kb, source_url, cssclasses
  title           # Title  then  ^key-title
  headings        ## 1 Introduction  then  ^key-s1-heading   (printed numbers kept; s1-2 for 1.2, sA for
                  Appendix A; unnumbered: ^key-<slug>-heading; Abstract: ^key-abstract-heading)
  run-in heading  <strong>Title</strong>  then  ^key-run-in-heading-001
  paragraph       text  then  ^key-p-001   (abstract paragraphs: ^key-abstract)
  list            items then ^key-list-001
  equation        $$ … \\tag{5} $$ then ^key-equation-005 (untagged: ^key-equation-u001)
  figure          ![[file]] ^key-fig1-artwork, then **[[#^key-fig1-artwork|Figure 1]].** caption ^key-fig1
  table           pipe table, then **Table 1.** caption, then ^key-table1
  footnote        <sup>1</sup> at the call site; <strong>Footnote 1. </strong>text ^key-footnote-1 after the block
  citations       <sup class="citation-group">&#91;[[#^key-ref-r001|1]]&#93;</sup>, numbered by first
                  appearance, with a collapsed margin callout listing the block's references
  cross-refs      "Figure 1", "Table 2", "Section 3", "Eq. (4)" link to the anchors above when they exist
  references      ## References, numbered, blank line between entries, ^key-ref-r001 at the end
"""
from __future__ import annotations

import re

import yaml

from .cite_format import format_ref
from .model import CITE_RE, Doc


# Author/package macros that KaTeX and Obsidian's MathJax lack → rendering-equivalent forms.
# Applied at render time only; the source-model TeX is unchanged and every rewrite is logged.
MACRO_MAP = [
    (r"\\label\{[^{}]*\}", ""),
    (r"\\mathds\{", r"\\mathbb{"),
    (r"\\nicefrac\{", r"\\tfrac{"),
    (r"\\resizebox\{[^{}]*\}\{[^{}]*\}\{(?:\$|\\\()(.*)(?:\$|\\\))\}", r"\1"),
    (r"\\bm\{", r"\\boldsymbol{"),
    (r"\\textsc\{", r"\\text{"),
    (r"\\mbox\{", r"\\text{"),
    (r"\\up(alpha|beta|gamma|delta|epsilon|zeta|eta|theta|iota|kappa|lambda|mu|nu|xi|pi|rho|sigma|tau|upsilon|phi|chi|psi|omega)(?![A-Za-z])", r"\\\1"),
    (r"\\(begin|end)\{multline\*?\}", r"\\\1{gathered}"),
]
RENDER_LOG: list = []
_CUR_LOC: list = [None]


def _log(rule, before, after):
    RENDER_LOG.append({"rule": rule, "before": before, "after": after, "loc": _CUR_LOC[0], "stage": "render"})


def normalise_tex(tex: str) -> str:
    # Math nested in \text{… $x$ …} would close the Markdown delimiter early: use \( \) instead.
    new = re.sub(r"(?<!\\)\$([^$]+?)(?<!\\)\$", r"\\(\1\\)", tex)
    if new != tex:
        _log("nested $ → \\( \\)", tex, new)
        tex = new
    for pat, rep in MACRO_MAP:
        new = re.sub(pat, rep, tex)
        if new != tex:
            _log("macro " + pat, tex, new)
            tex = new
    return tex


def protect_math(tex: str, in_table: bool = False) -> str:
    tex = normalise_tex(tex)
    # Obsidian would read [[ / ]] as a wikilink and | as a table separator.
    tex = tex.replace("[[", r"[\![").replace("]]", r"]\!]")
    if in_table:
        tex = tex.replace("|", r"\vert ")
    return tex


def fix_inline_math(s: str, in_table=False) -> str:
    return re.sub(r"(?<!\\)\$(?!\$)([^$]+?)(?<!\\)\$", lambda m: "$" + protect_math(m.group(1), in_table) + "$", s)


def slug(s: str) -> str:
    return re.sub(r"[^0-9a-z]+", "-", (s or "").lower()).strip("-")


def label_anchor(label: str, kind: str) -> str | None:
    """'Figure 3' → fig3, 'Supplementary Figure S2' → sfig2, 'Extended Data Fig. 1' → edfig1,
    'Table 2' → table2, 'Table S1' → stable1. None when no number can be read."""
    m = re.search(r"([A-Z]?\d+(?:\.\d+)*[A-Za-z]?)\s*$", (label or "").strip().rstrip(".:"))
    if not m:
        return None
    num = m.group(1)
    low = label.lower()
    pre = "fig" if kind == "figure" else "table"
    if "extended data" in low:
        pre = "ed" + pre
    elif "supplementary" in low or "supporting" in low or re.match(r"S\d", num):
        pre = "s" + pre
        num = num.lstrip("S")
    return pre + slug(num).replace("-", "")


NUM_HEAD = re.compile(r"^((?:Appendix\s+)?(?:[A-Z]|\d+)(?:\.\d+)*)\.?\s+(?=\S)")


class Renderer:
    def __init__(self, doc: Doc, key: str, version_in_kb: str | None = None):
        self.doc, self.key = doc, key
        self.version_in_kb = version_in_kb
        self.num: dict[str, int] = {}     # ref key → display number (first appearance)
        self.counters: dict[str, int] = {}
        self.used_ids: set[str] = set()

    # ------------------------------------------------------------------ numbering
    def _assign(self, text: str, fn_done: set | None = None):
        """Number citations in reading order. A footnote's citations are numbered at its first
        call site, in place, before any citation that follows the marker in the same text."""
        fn_done = self._fn_done if fn_done is None else fn_done
        for m in re.finditer(r"⟦c:([^⟧]+)⟧|\[\^(\w+)\]", text or ""):
            if m.group(2):
                fk = m.group(2)
                if fk not in fn_done:
                    fn_done.add(fk)
                    self._assign(self.doc.footnotes.get(fk, ""), fn_done)
                continue
            for k in m.group(1).split("|"):
                if k not in self.doc.refs:
                    continue  # reported by checks as tokens_without_ref_entry
                if k not in self.num:
                    self.num[k] = len(self.num) + 1

    def number_citations(self):
        self._fn_done = set()
        for b in self.doc.blocks:
            for field in ("text", "caption", "md", "note"):
                self._assign(b.get(field) or "")
            for it in (b.get("items") or []) + (b.get("lines") or []):
                self._assign(it)

    def anchor(self, k: str) -> str:
        return f"{self.key}-ref-r{self.num[k]:03d}"

    def next_id(self, kind: str, prefix: str | None = None) -> str:
        self.counters[kind] = self.counters.get(kind, 0) + 1
        return f"{prefix or self.key}-{kind}-{self.counters[kind]:03d}"

    def unique(self, aid: str) -> str:
        base, n = aid, 1
        while aid in self.used_ids:
            n += 1
            aid = f"{base}-{n}"
        self.used_ids.add(aid)
        return aid

    # ------------------------------------------------------------------ inline
    def cites(self, text: str) -> tuple[str, list[str]]:
        used = []

        def rep(m):
            keys = [k for k in m.group(1).split("|") if k in self.num]
            used.extend(k for k in keys if k not in used)
            inner = ",".join(f"[[#^{self.anchor(k)}|{self.num[k]}]]" for k in keys)
            return f'<sup class="citation-group">&#91;{inner}&#93;</sup>' if inner else ""
        return CITE_RE.sub(rep, text or ""), used

    def footnote_marks(self, text: str) -> tuple[str, list[str]]:
        called = []

        def rep(m):
            k = m.group(1)
            if k not in self.doc.footnotes:
                return m.group(0)
            if k not in self.fn_num:
                self.fn_num[k] = len(self.fn_num) + 1
            if k not in self.fn_done:
                called.append(k)
            return f"<sup>{self.fn_num[k]}</sup>"
        return re.sub(r"\[\^(\w+)\]", rep, text or ""), called

    def xrefs(self, text: str, ns: str | None) -> str:
        """Link printed figure/table/section/equation mentions to their anchors (outside math,
        links and tags). Only numbers with an existing anchor are linked."""
        targets = self.targets.get(ns or "", {})

        def link(kind, num, shown):
            aid = targets.get(kind, {}).get(num)
            return f"[[#^{aid}|{shown}]]" if aid else shown

        def seq(kind, m, paren=False):
            word, rest = m.group(1), m.group(2)

            def one(n):
                raw = n.group(0)
                core = raw.strip("()")
                base = re.match(r"[A-Z]?\d+(?:\.\d+)*", core)
                key = base.group(0) if base else core
                if kind == "figure" and not targets.get("figure", {}).get(key):
                    key = core
                res = link(kind, key, core)
                return raw.replace(core, res) if res != core else raw
            return word + re.sub(r"\(?[A-Z]?\d+(?:\.\d+)*[a-z]?\)?", one, rest)

        PATS = [("figure", r"\b((?:Supplementary |Extended Data )?(?:Figures?|Figs?\.)\s+)((?:S?\d+[a-z]?)(?:\s*(?:,|–|-|and|&)\s*S?\d+[a-z]?)*)"),
                ("table", r"\b((?:Supplementary |Extended Data )?Tables?\s+)((?:S?\d+)(?:\s*(?:,|–|-|and|&)\s*S?\d+)*)"),
                ("section", r"\b((?:Sections?|Sects?\.|§)\s*)(\d+(?:\.\d+)*(?:\s*(?:,|and|&)\s*\d+(?:\.\d+)*)*)"),
                ("section", r"\b(Appendix\s+)([A-Z](?:\.\d+)*)\b"),
                ("equation", r"\b((?:Equations?|Eqs?\.)\s*)(\(?[A-Z]?\d+(?:\.\d+)*[a-z]?\)?(?:\s*(?:,|–|-|and|&)\s*\(?[A-Z]?\d+(?:\.\d+)*[a-z]?\)?)*)")]
        parts = re.split(r"(\$\$.*?\$\$|(?<!\\)\$[^$]+?(?<!\\)\$|\[\[[^\]]*\]\]|<[^>]+>|\[[^\]]*\]\([^)]*\))", text, flags=re.S)
        for i in range(0, len(parts), 2):
            for kind, pat in PATS:
                if kind == "section" and pat.startswith(r"\b(Appendix"):
                    parts[i] = re.sub(pat, lambda m: m.group(1) + link("section", "Appendix " + m.group(2), m.group(2)), parts[i])
                else:
                    parts[i] = re.sub(pat, lambda m, k=kind: seq(k, m), parts[i])
        return "".join(parts)

    def inline(self, text: str, ns: str | None, in_table=False) -> tuple[str, list[str], list[str]]:
        s, used = self.cites(fix_inline_math(text or "", in_table))
        s, called = self.footnote_marks(s)
        return self.xrefs(s, ns), used, called

    def ref_callout(self, used: list[str]) -> str:
        if not used:
            return ""
        lines = [f"> [!cite|margin llm]- References ({len(used)})"]
        for k in used:
            lines.append(f"> - [[#^{self.anchor(k)}|{self.num[k]}]] {self.full[k]}")
        return "\n".join(lines) + "\n\n"

    def footnote_blocks(self, called: list[str], kp: str) -> str:
        out = []
        for k in called:
            if k in self.fn_done:
                continue
            self.fn_done.add(k)
            txt, used, inner = self.inline(self.doc.footnotes[k], None)
            out.append(self.ref_callout(used) + f"<strong>Footnote {self.fn_num[k]}. </strong>{txt}\n\n"
                       f"^{self.unique(f'{kp}-footnote-{self.fn_num[k]}')}\n")
            out.append(self.footnote_blocks(inner, kp))
        return "\n".join(x for x in out if x)

    # ------------------------------------------------------------------ anchors for cross-references
    def heading_anchor(self, b: dict, kp: str) -> tuple[str, str]:
        """(displayed heading text, anchor id)."""
        text = b["text"].strip()
        number = (b.get("number") or "").strip()
        if number and not text.startswith(number):
            shown = f"{number} {text}"
        else:
            shown = text
            m = NUM_HEAD.match(text)
            number = m.group(1) if m else ""
        if text.lower().rstrip(".:") == "abstract":
            return shown, f"{kp}-abstract-heading"
        if number:
            n = re.sub(r"^Appendix\s+", "", number)
            return shown, f"{kp}-s{n.replace('.', '-')}-heading"
        return shown, f"{kp}-{slug(text)[:60]}-heading"

    def collect_targets(self):
        """Pre-pass: the anchor every figure/table/section/equation will get, per namespace."""
        self.targets: dict[str, dict] = {}
        for b in self.doc.blocks:
            ns = b.get("ns") or ""
            kp = self.key + (f"-{ns}" if ns else "")
            t = self.targets.setdefault(ns, {"figure": {}, "table": {}, "section": {}, "equation": {}})
            if b["type"] == "figure" and not b.get("unlabelled"):
                a = label_anchor(b.get("label") or "", "figure")
                if a:
                    b["_anchor"] = f"{kp}-{a}"
                    num = re.search(r"S?\d+[A-Za-z]?\s*$", b["label"].strip()).group(0)
                    t["figure"].setdefault(num, f"{kp}-{a}-artwork")
            elif b["type"] == "table":
                a = label_anchor(b.get("label") or "", "table")
                if a:
                    b["_anchor"] = f"{kp}-{a}"
                    num = re.search(r"S?\d+[A-Za-z]?\s*$", b["label"].strip().rstrip(".:")).group(0)
                    t["table"].setdefault(num, f"{kp}-{a}")
            elif b["type"] == "heading":
                shown, aid = self.heading_anchor(b, kp)
                b["_shown"], b["_anchor"] = shown, aid
                m = re.search(r"-s([0-9A-Za-z-]+)-heading$", aid)
                if m:
                    num = m.group(1).replace("-", ".")
                    t["section"].setdefault(num, aid)
                    if re.fullmatch(r"[A-Z](\.\d+)*", num):
                        t["section"].setdefault("Appendix " + num, aid)
            elif b["type"] == "math" and b.get("tag"):
                tag = b["tag"].strip()
                a = f"{kp}-equation-{int(tag):03d}" if tag.isdigit() else f"{kp}-equation-{slug(tag)}"
                b["_anchor"] = a
                t["equation"].setdefault(tag, a)

    # ------------------------------------------------------------------ render
    def render(self) -> str:
        RENDER_LOG.clear()
        try:
            return self._render()
        finally:
            self.changes = list(RENDER_LOG)
            _CUR_LOC[0] = None

    def _render(self) -> str:
        d = self.doc
        self.number_citations()
        self.full = {k: format_ref(r) for k, r in d.refs.items()}
        self.fn_num, self.fn_done = {}, set()
        self.collect_targets()
        m = d.meta
        fm = {"citekey": self.key, "title": m.get("title"), "authors": m.get("authors") or [],
              "publication_date": m.get("date"), "venue": m.get("venue"), "doi": m.get("doi"),
              "version_in_kb": self.version_in_kb or m.get("version_in_kb"),
              "source_url": m.get("source_url") or (None if (d.source.get("url") or "").startswith("file://")
                                                     else d.source.get("url")),
              "cssclasses": ["paper-margin"]}
        fm = {k: v for k, v in fm.items() if v not in (None, "", [])}
        title = m.get("title") or self.key
        out = ["---\n" + yaml.safe_dump(fm, sort_keys=False, allow_unicode=True, width=100) + "---\n",
               f"# {title}\n\n^{self.unique(self.key + '-title')}\n"]
        in_abstract = False
        for b in d.blocks:
            t = b["type"]
            _CUR_LOC[0] = b.get("loc")
            ns = b.get("ns")
            kp = self.key + (f"-{ns}" if ns else "")
            called: list[str] = []
            if t == "heading":
                if b["text"].strip().lower() == title.strip().lower() and not ns:
                    continue
                txt, _ = self.cites(fix_inline_math(b["_shown"]))     # no cross-ref links in headings
                txt, called = self.footnote_marks(txt)
                in_abstract = b["_anchor"].endswith("-abstract-heading")
                if b["level"] >= 5:      # paragraph-level heading printed run-in
                    out.append(f"<strong>{txt}</strong>\n\n^{self.unique(self.next_id('run-in-heading', kp))}\n")
                else:
                    out.append("#" * b["level"] + " " + txt + f"\n\n^{self.unique(b['_anchor'])}\n")
            elif t == "para":
                txt, used, called = self.inline(b["text"], ns)
                pid = self.next_id("p", kp)
                if in_abstract and not ns:
                    n = sum(1 for x in self.used_ids if x.startswith(f"{kp}-abstract") and not x.endswith("heading"))
                    pid = f"{kp}-abstract" + (f"-{n + 1}" if n else "")
                out.append(self.ref_callout(used) + txt + f"\n\n^{self.unique(pid)}\n")
            elif t == "list":
                items, used = [], []
                for k, it in enumerate(b["items"]):
                    s, u, c = self.inline(it, ns)
                    used += [x for x in u if x not in used]
                    called += c
                    items.append((f"{k + 1}. " if b.get("ordered") else "- ") + s)
                out.append(self.ref_callout(used) + "\n".join(items) + f"\n\n^{self.unique(self.next_id('list', kp))}\n")
            elif t == "math":
                tex = protect_math(b["tex"])
                tag = f" \\tag{{{b['tag']}}}" if b.get("tag") else ""
                aid = b.get("_anchor") or self.next_id("equation-u", kp).replace("equation-u-", "equation-u")
                out.append(f"$$\n{tex}{tag}\n$$\n\n^{self.unique(aid)}\n")
            elif t == "figure":
                imgs = "\n".join(f"![[{im}]]" for im in b.get("images") or [])
                art = imgs + "\n" if imgs else "> [!note] Artwork not exported\n"
                if b.get("unlabelled") or not b.get("_anchor"):
                    a = f"{kp}-{slug(b.get('region_label') or b.get('label') or 'unlabelled-figure')}"
                    cap, used, called = self.inline(b.get("caption") or "", ns)
                    body = art + f"^{self.unique(a + '-artwork')}\n\n"
                    body += self.ref_callout(used) + (f"{cap}\n\n^{self.unique(a)}\n" if cap else
                                                      f"*{b.get('nav') or 'Unlabelled artwork'}; no printed caption.*\n")
                    out.append(body)
                    continue
                label = b.get("label")
                cap, used, called = self.inline(b.get("caption") or "", ns)
                a = b["_anchor"]
                body = art + f"^{self.unique(a + '-artwork')}\n\n"
                body += self.ref_callout(used) + f"**[[#^{a}-artwork|{label}]].** {cap}".rstrip() + f"\n\n^{self.unique(a)}\n"
                out.append(body)
            elif t == "table":
                cap, u1, c1 = self.inline(b.get("caption") or "", ns)
                md, u2, c2 = self.inline(b.get("md") or "", ns, in_table=True)
                note, u3, c3 = self.inline(b.get("note") or "", ns)
                called = c1 + c2 + c3
                used = list(dict.fromkeys(u1 + u2 + u3))
                label = b.get("label") or ""
                s = self.ref_callout(used) + (md or "> [!note] Table content not available") + "\n\n"
                if label or cap:
                    s += (f"**{label}.** " if label else "") + cap + "\n\n"
                if note:
                    s += f"*Note:* {note}\n\n"
                aid = b.get("_anchor") or self.next_id("table", kp)
                out.append(s + f"^{self.unique(aid)}\n")
            elif t == "algorithm":
                cap, used, called = self.inline(b.get("caption") or "", ns)
                lines = []
                for ln in b["lines"]:
                    x, u, c = self.inline(ln, ns)
                    lines.append(x)
                    used += [k for k in u if k not in used]
                    called += c
                aid = f"{kp}-{slug(b['label'])}" if b.get("label") else self.next_id("algorithm", kp)
                head = (f"**{b['label']}.** " if b.get("label") else "") + cap
                out.append(self.ref_callout(used) + (head + "\n\n" if head.strip() else "") +
                           "  \n".join(lines) + f"\n\n^{self.unique(aid)}\n")
            elif t == "code":
                head = ""
                if b.get("label") or b.get("caption"):
                    cap, used, called = self.inline(b.get("caption") or "", ns)
                    head = self.ref_callout(used) + (f"**{b['label']}.** " if b.get("label") else "") + cap + "\n\n"
                aid = f"{kp}-{slug(b['label'])}" if b.get("label") else self.next_id("code", kp)
                out.append(head + "```text\n" + b["text"] + f"\n```\n\n^{self.unique(aid)}\n")
            if called:
                out.append(self.footnote_blocks(called, kp))
        # footnotes never called from the text: kept after the body, in source order
        rest = [k for k in d.footnotes if k not in self.fn_done]
        for k in rest:
            self.fn_num.setdefault(k, len(self.fn_num) + 1)
        if rest:
            out.append(self.footnote_blocks(rest, self.key))
        # References: cited in first-appearance order, then uncited source entries in original order
        if d.refs:
            out.append("## References\n")
        cited = sorted(self.num, key=self.num.get)
        lines = [f"{self.num[k]}. {self.full[k]} ^{self.anchor(k)}" for k in cited if k in self.full]
        uncited = [k for k in d.refs if k not in self.num]
        n = len(self.num)
        for k in uncited:
            n += 1
            self.num[k] = n
            lines.append(f"{n}. {self.full[k]} ^{self.anchor(k)}")
        if lines:
            out.append("\n\n".join(lines) + "\n")
        self.uncited = uncited
        md = "\n".join(x for x in out if x)
        md = re.sub(r"\n{3,}", "\n\n", md)
        return md.rstrip("\n") + "\n"
