"""arXiv (LaTeXML) HTML → Doc. Math comes from the author's TeX via the `alttext` annotation."""
from __future__ import annotations

import re
import time
from urllib.parse import urljoin
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup, Tag

from ..htmlinline import tidy, to_md
from ..model import Doc, Ref, cite_token
from ..traverse import text_accounting
from ..tables import add_table, cell, span_of
from ..util import bs_loc, http_get, sha256_bytes, ws

ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def arxiv_meta(aid: str) -> dict:
    from ..sources import arxiv_abs, arxiv_api_entry
    e = arxiv_api_entry(aid)
    if e is None:
        a = arxiv_abs(aid)
        v = re.search(r"v(\d+)$", aid)
        if v:   # the requested version's own date
            a["updated"] = next((x["date"] for x in a["versions"] if x["v"] == int(v.group(1))), a["updated"])
        return a
    vid = e.findtext("a:id", namespaces=ATOM).rsplit("/", 1)[-1]
    return {
        "arxiv_id": re.sub(r"v\d+$", "", vid), "latest_version": vid,
        "title": ws(e.findtext("a:title", namespaces=ATOM)),
        "authors": [ws(a.findtext("a:name", namespaces=ATOM)) for a in e.findall("a:author", ATOM)],
        "published": e.findtext("a:published", namespaces=ATOM)[:10],
        "updated": e.findtext("a:updated", namespaces=ATOM)[:10],
        "doi": e.findtext("arxiv:doi", namespaces=ATOM),
        "journal_ref": e.findtext("arxiv:journal_ref", namespaces=ATOM),
    }


HEAD_LEVEL = {"ltx_title_section": 2, "ltx_title_appendix": 2, "ltx_title_subsection": 3,
              "ltx_title_subsubsection": 4, "ltx_title_paragraph": 5, "ltx_title_subparagraph": 5}
# Elements not converted into body content, each with its record class (ltx_abstract and
# ltx_bibliography are converted separately).
SKIP = {"ltx_authors": "administrative", "ltx_dates": "administrative", "ltx_page_footer": "furniture",
        "ltx_role_affiliation": "administrative", "ltx_TOC": "duplicate", "ltx_page_navbar": "furniture",
        "ltx_bibliography": None, "ltx_abstract": None, "ltx_acknowledgements": "administrative"}


class ArxivConverter:
    def __init__(self, aid: str, assets_dir, key_prefix: str):
        self.aid = aid
        self.assets_dir = assets_dir
        self.kp = key_prefix
        self.fn_n = 0
        self.fig_n = 0

    # ---------- inline hooks ----------
    def _math(self, t: Tag):
        if t.name == "math":
            tex = t.get("alttext") or ""
            tex = tex.strip().replace("\n", " ")
            # \text{… $x$ …} inside alttext: inner dollars would end the Markdown math span
            new = re.sub(r"(?<!\\)\$([^$]+?)(?<!\\)\$", r"\\(\1\\)", tex)
            if new != tex:
                self.doc.change("nested $ in alttext → \\( \\)", tex, new, bs_loc(t))
                tex = new
            # A bare "%" ends a TeX line comment in alttext; drop trailing comment fragments.
            return f"${tex}$" if tex else ""
        return None

    def _cite(self, t: Tag):
        if not (t.name == "cite" and "ltx_cite" in (t.get("class") or [])):
            return None
        keys, parts = [], []
        narrative = "ltx_citemacro_citet" in t.get("class")

        def isbib(n):
            return isinstance(n, Tag) and n.name == "a" and n.get("href", "").startswith("#bib.")

        def rec(n):
            for ch in n.children:
                if isbib(ch):
                    keys.append(ch["href"][1:])
                    txt = ws(ch.get_text())
                    # numeric anchor -> placeholder; author-year anchor in \citet keeps the names
                    if narrative and not re.fullmatch(r"[\d\s,–-]+", txt):
                        parts.append(re.sub(r",?\s*\(?\d{4}[a-z]?\)?$", "", txt) + "\x00")
                    else:
                        parts.append("\x00")
                elif isinstance(ch, Tag):
                    rec(ch)
                else:
                    parts.append(str(ch))
        rec(t)
        if not keys:
            return None
        self.doc.cite(ws(t.get_text()), keys, bs_loc(t))
        s = "".join(parts)
        seen = [False]

        def repl(m):
            if seen[0]:
                return ""
            seen[0] = True
            return cite_token(keys)
        s = re.sub(r"[\[(]?\s*\x00(?:\s*[,;]?\s*[^\x00\[\]()]{0,40}?\x00)*\s*[\])]?", repl, s) \
            if not narrative else re.sub(r"[\[(]?\s*\x00\s*[\])]?", "\x00", s)
        if narrative:
            # "A et al. [1] and B [2]" -> keep names, one group at the end of each name
            s = re.sub(r"\x00", lambda m: "\x01", s)
            out, i = [], 0
            for seg in s.split("\x01"):
                out.append(seg)
                if i < len(keys):
                    out.append(cite_token([keys[i]]))
                i += 1
            s = "".join(out[: 2 * len(keys)]) + "".join(out[2 * len(keys):])
        return ws(s)

    def _ref(self, t: Tag):
        if t.name == "a" and "ltx_ref" in (t.get("class") or []):
            return t.get_text()
        return None

    def _note(self, t: Tag):
        if t.name == "span" and "ltx_note" in (t.get("class") or []) and "ltx_role_footnote" in t.get("class"):
            self.fn_n += 1
            content = t.find(class_="ltx_note_content")
            if content:
                for m in content.find_all(class_="ltx_note_mark"):
                    m.decompose()
                for tg in content.find_all(class_="ltx_tag"):
                    tg.decompose()
                self.doc.footnotes[f"fn{self.fn_n}"] = tidy(to_md(content, self.hooks))
            return f"[^fn{self.fn_n}]"
        return None

    @property
    def hooks(self):
        return [self._math, self._cite, self._note, self._ref]

    def inline(self, node) -> str:
        return tidy(to_md(node, self.hooks))

    # ---------- blocks ----------
    def equation(self, tbl: Tag):
        rows = tbl.find_all("tr", class_="ltx_eqn_row")
        lines, tags = [], []
        for r in rows:
            cells = []
            for td in r.find_all("td", class_="ltx_eqn_cell"):
                if "ltx_eqn_eqno" in (td.get("class") or []):
                    continue
                ms = td.find_all("math")
                if ms:
                    tex = " ".join((m.get("alttext") or "").strip() for m in ms)
                    cells.append(re.sub(r"\\displaystyle\s*", "", tex).strip())
                elif td.get_text(strip=True):
                    cells.append(r"\text{" + ws(td.get_text()) + "}")
            tag_td = r.find("td", class_="ltx_eqn_eqno")
            tag = ws(tag_td.get_text()).strip("()") if tag_td else ""
            if cells:
                lines.append(cells)
                tags.append(tag)
        if not lines:
            return
        tagged = [t for t in tags if t]
        aligned = any(len(c) > 1 for c in lines) or len(lines) > 1
        # One display block per tag: KaTeX allows one \tag per display.
        groups, cur = [], []
        for c, t in zip(lines, tags):
            cur.append((c, t))
            if t and len(tagged) > 1:
                groups.append(cur)
                cur = []
        if cur:
            if groups and not any(t for _, t in cur):
                groups[-1].extend(cur)
            else:
                groups.append(cur)
        for g in groups:
            if aligned:
                body = r" \\ ".join(" & ".join(c) for c, _ in g)
                tex = r"\begin{aligned}" + body + r"\end{aligned}"
            else:
                tex = g[0][0][0]
            gt = [t for _, t in g if t]
            self.doc.add("math", tex=tex, tag=gt[0] if gt else "", source_id=tbl.get("id", ""))

    @staticmethod
    def own_caption(el: Tag):
        return el.find("figcaption", recursive=False)

    def figure(self, fig: Tag):
        """A LaTeXML float. An outer float without its own caption that wraps captioned panels
        (side-by-side algorithms, tables or figures) is split so that every panel survives."""
        if not self.own_caption(fig):
            panels = [p for p in fig.find_all(["figure", "div"])
                      if self.own_caption(p) and not any(self.own_caption(a) for a in p.parents
                                                         if a is not fig and fig in a.parents)]
            if panels:
                for p in panels:
                    self.doc.cur_loc = bs_loc(p)
                    self.float_(p)
                return
        self.float_(fig)

    def float_(self, fig: Tag):
        cap = self.own_caption(fig) or fig.find("figcaption")
        label, caption = "", ""
        if cap:
            tag = cap.find(class_="ltx_tag")
            if tag:
                label = ws(tag.get_text()).rstrip(":").strip()
                tag.decompose()
            caption = self.inline(cap)
            cap.extract()
        cls = fig.get("class") or []
        listing = fig.find(class_="ltx_listing")
        if listing is not None and not fig.find("img"):
            self.listing(listing, label, caption, fig.get("id", ""))
            return
        tab = fig.find(class_="ltx_tabular")
        if tab is not None and ("ltx_table" in cls or label.lower().startswith("table") or not fig.find("img")):
            add_table(self.doc, self.table_rows(tab), label, caption, source_id=fig.get("id", ""))
            return
        if "ltx_table" in cls:
            self.doc.add("table", md="", label=label, caption=caption, source_id=fig.get("id", ""),
                         images=[])
            return
        # sub-captions of panels ("(a) …") belong to the figure's caption text
        subs = [ws(self.inline(c)) for c in fig.find_all("figcaption")]
        if subs:
            caption = (caption + " " + " ".join(subs)).strip()
        imgs = []
        for im in fig.find_all("img"):
            src = im.get("src")
            if not src:
                continue
            url = urljoin("https://arxiv.org/html/", src)
            self.fig_n += 1
            ext = url.rsplit(".", 1)[-1].lower()[:4]
            name = f"{self.kp}-fig-{self.fig_n}.{ext}"
            try:
                body, meta = http_get(url, binary=True)
                if meta["status"] == 200:
                    (self.assets_dir / name).write_bytes(body)
                    self.doc.assets.append({"file": name, "url": url, "sha256": meta["sha256"], "loc": bs_loc(im)})
                    imgs.append(name)
                else:
                    self.doc.notes.append(f"figure image HTTP {meta['status']}: {url}")
            except RuntimeError:
                self.doc.notes.append(f"figure image not retrieved: {url}")
        # Figures without <img> (e.g. TikZ rendered as SVG) are recorded, not dropped.
        if not imgs and fig.find("svg"):
            self.doc.notes.append(f"{label or fig.get('id')}: vector artwork (inline SVG) not exported")
        self.doc.add("figure", images=imgs, label=label, caption=caption, source_id=fig.get("id", ""))

    def listing(self, listing: Tag, label="", caption="", sid=""):
        """Pseudocode keeps its statement labels and editable math (algorithm block); verbatim
        code listings stay code."""
        rows = listing.find_all(class_="ltx_listingline")
        if listing.find("math"):
            lines = [self.inline(l) for l in rows] or [self.inline(listing)]
            self.doc.add("algorithm", lines=[l for l in lines if l], label=label, caption=caption, source_id=sid)
        else:
            lines = [l.get_text().rstrip() for l in rows] or listing.get_text("\n").split("\n")
            self.doc.add("code", text="\n".join(lines).strip("\n"), label=label, caption=caption, source_id=sid)

    def table_rows(self, tab: Tag) -> list:
        """Source cells of a LaTeXML tabular (<table>/<tr>/<td> or span.ltx_tr/span.ltx_td)."""
        def is_row(e):
            return isinstance(e, Tag) and (e.name == "tr" or "ltx_tr" in (e.get("class") or []))

        def is_cell(e):
            return isinstance(e, Tag) and (e.name in ("td", "th") or {"ltx_td", "ltx_th"} & set(e.get("class") or []))
        rows = []
        for tr in [e for e in tab.find_all(True) if is_row(e) and tab in e.parents]:
            if any(is_row(a) for a in tr.parents if a is not tab and tab in a.parents):
                continue          # rows of a nested tabular belong to their cell
            head = tr.find_parent(["thead"]) is not None or tr.find_parent(class_="ltx_thead") is not None
            cells = []
            for c in [e for e in tr.children if is_cell(e)]:
                pic = c.find(class_="ltx_picture")
                txt = self.inline(c) or (ws(pic.get_text(" ")) if pic else "")
                cells.append(cell(txt, span_of(c, "rowspan"), span_of(c, "colspan"),
                                  head or c.name == "th" or "ltx_th" in (c.get("class") or [])))
            if cells:
                rows.append(cells)
        return rows

    def walk(self, node: Tag):
        for ch in node.children:
            if not isinstance(ch, Tag):
                continue
            cls = ch.get("class") or []
            sk = next((c for c in cls if c in SKIP), None)
            if sk or ch.name in ("nav", "footer", "header", "script", "style"):
                kind = SKIP.get(sk, "furniture") if sk else ("duplicate" if ch.name == "nav" else "furniture")
                text = ws(ch.get_text(" "))
                if kind and text and ch.name not in ("script", "style"):
                    self.doc.exclude(text, bs_loc(ch), kind, f"<{ch.name} class={sk or ''}>")
                continue
            if ch.name in ("h1",) and "ltx_title_document" in cls:
                continue
            self.doc.cur_loc = bs_loc(ch)
            if re.fullmatch(r"h[2-6]", ch.name or "") and "ltx_title" in cls:
                lvl = next((v for k, v in HEAD_LEVEL.items() if k in cls), 3)
                number = ""
                for tg in ch.find_all(class_="ltx_tag"):
                    number = number or ws(tg.get_text()).rstrip(".").strip()
                    tg.decompose()
                txt = self.inline(ch)
                if txt:
                    self.doc.add("heading", level=lvl, text=txt, number=number)
                continue
            if ch.name == "p":
                txt = self.inline(ch)
                if txt:
                    self.doc.add("para", text=txt, source_id=ch.get("id", ""))
                continue
            if ch.name == "table" and ("ltx_equation" in cls or "ltx_equationgroup" in cls):
                self.equation(ch)
                continue
            if ch.name == "figure":
                self.figure(ch)
                continue
            if ch.name in ("ul", "ol"):
                items = []
                for li in ch.find_all("li", recursive=False):
                    for tg in li.find_all(class_="ltx_tag", recursive=False):
                        tg.decompose()
                    items.append(self.inline(li))
                self.doc.add("list", ordered=ch.name == "ol", items=items)
                continue
            if "ltx_listing" in cls or "ltx_algorithm" in cls:
                if ch.find(class_="ltx_listingline") or ch.get_text(strip=True):
                    self.listing(ch)
                    continue
            self.walk(ch)

    def bibliography(self, soup):
        for li in soup.find_all("li", class_="ltx_bibitem"):
            blocks = [self.inline(b) for b in li.find_all(class_="ltx_bibblock")]
            raw = " ".join(b for b in blocks if b)
            ids = {}
            m = re.search(r"\b(?:arXiv:|arxiv\.org/abs/)\s*(\d{4}\.\d{4,5}|[a-z\-]+/\d{7})(v\d+)?", raw, re.I)
            if m:
                ids["arxiv"] = m.group(1)
            m = re.search(r"\b10\.\d{4,9}/[^\s,;]+[^\s,;.)]", raw)
            if m:
                ids["doi"] = m.group(0)
            for a in li.find_all("a", href=True):
                if a["href"].startswith("http"):
                    ids.setdefault("url", a["href"])
            # LaTeXML natbib layout: block 1 authors, block 2 title, block 3 venue/year.
            f = {}
            if len(blocks) >= 2:
                f = {"authors_raw": blocks[0].rstrip("."), "title": blocks[1].rstrip("."),
                     "rest": " ".join(blocks[2:])}
            self.doc.refs[li["id"]] = Ref(li["id"], raw, f, ids, loc=bs_loc(li))

    def convert(self) -> Doc:
        meta = arxiv_meta(self.aid)
        vid = meta["latest_version"]
        self.base = f"https://arxiv.org/html/{vid}"
        body, info = http_get(self.base + "/", ttl_days=365)
        if info["status"] != 200:
            raise RuntimeError(f"no arXiv HTML for {vid}")
        soup = BeautifulSoup(body, "lxml")
        self.doc = Doc(
            route="arxiv_html",
            source={"url": info["url"], "sha256": info["sha256"], "retrieved": time.strftime("%Y-%m-%d"),
                    "format": "arXiv LaTeXML HTML (author TeX)", "version": vid, "edition": vid,
                    "matching_pdf": f"https://arxiv.org/pdf/{vid}"},
            meta={"title": meta["title"], "authors": meta["authors"], "arxiv": meta,
                  "date": meta["updated"], "venue": "arXiv",
                  "doi": f"10.48550/arXiv.{meta['arxiv_id']}",
                  "version_in_kb": f"arXiv {vid} (LaTeXML HTML of author TeX)",
                  "source_url": f"https://arxiv.org/abs/{vid}"},
        )
        self.doc.add_source_file("article", info["url"], info["sha256"], "text/html; arXiv LaTeXML",
                                 version=vid, retrieved=time.strftime("%Y-%m-%d"), parser="ArxivConverter")
        art = soup.find("article") or soup
        self.doc.inventory = {
            "math_nodes": len(art.find_all("math")),
            "display_equation_tables": len(art.find_all("table", class_=re.compile("ltx_equation"))),
            "tagged_equations": len(art.find_all("span", class_="ltx_tag_equation")),
            "figures": len(art.find_all("figure", class_="ltx_figure")),
            "tables": len(art.find_all("figure", class_="ltx_table")),
            "bib_items": len(art.find_all("li", class_="ltx_bibitem")),
            "cite_anchors": len(art.select('cite a[href^="#bib."]')),
            "errors_in_source": len(art.find_all(class_="ltx_ERROR")),
        }
        abs_ = art.find(class_="ltx_abstract")
        if abs_:
            self.doc.cur_loc = bs_loc(abs_)
            self.doc.add("heading", level=2, text="Abstract")
            for p in abs_.find_all("p"):
                self.doc.add("para", text=self.inline(p), loc=bs_loc(p))
        self.walk(art)
        self.bibliography(art)
        # ancillary files (arXiv anc/): listed on the abstract page of the same version
        try:
            from ..supplements import supp
            absb, _ = http_get(f"https://arxiv.org/abs/{vid}", ttl_days=30)
            for name in sorted(set(re.findall(rf'href="/src/{re.escape(vid)}/anc/([^"]+)"', absb.decode("utf-8", "ignore")))):
                self.doc.supplements.append(supp(f"Ancillary file {name}", f"https://arxiv.org/src/{vid}/anc/{name}",
                                                 "arXiv ancillary file"))
        except RuntimeError:
            self.doc.notes.append("arXiv abstract page not retrieved: ancillary files not checked")
        vis = BeautifulSoup(str(art), "lxml")
        for t in vis.select("math, script, style, .ltx_tag_equation, .ltx_eqn_eqno, .ltx_tag, .ltx_page_footer, "
                            ".ltx_page_navbar, .ltx_TOC"):
            t.decompose()
        self.doc.inventory["text_accounting"] = text_accounting(vis.get_text(" "), self.doc)
        if self.doc.inventory["errors_in_source"]:
            self.doc.notes.append(f"{self.doc.inventory['errors_in_source']} LaTeXML ltx_ERROR nodes in source "
                                  "(unknown macros); affected text needs PDF check")
        return self.doc
