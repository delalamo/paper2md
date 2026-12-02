"""JATS XML (Europe PMC / PMC / publisher) → Doc."""
from __future__ import annotations

import re
from pathlib import Path
import time

from lxml import etree

from ..htmlinline import escape_text, tidy
from ..model import Doc, Ref, cite_token
from ..texjs import mathml_to_latex
from ..traverse import section_class, text_accounting
from ..tables import add_table, cell
from ..util import http_get, ws, xml_loc

MML = "http://www.w3.org/1998/Math/MathML"
XL = "{http://www.w3.org/1999/xlink}href"
BLOCK = {"disp-formula", "fig", "table-wrap", "list", "disp-quote", "boxed-text", "fig-group", "graphic",
         "supplementary-material", "media"}


def strip_texdoc(tex: str) -> str:
    """tex-math often holds a whole LaTeX document; keep only the expression."""
    m = re.search(r"\\begin\{document\}(.*)\\end\{document\}", tex, re.S)
    if m:
        tex = m.group(1)
    tex = tex.strip()
    for a, b in (("$$", "$$"), ("\\[", "\\]"), ("$", "$"), ("\\(", "\\)")):
        if tex.startswith(a) and tex.endswith(b) and len(tex) > len(a) + len(b):
            tex = tex[len(a):-len(b)].strip()
            break
    tex = re.sub(r"\\begin\{(equation\*?)\}(.*)\\end\{\1\}", r"\2", tex, flags=re.S).strip()
    return re.sub(r"\s*\n\s*", " ", tex)


class JatsConverter:
    def __init__(self, pmcid: str, assets_dir, key_prefix: str, version: int | None = None,
                 xml_url: str | None = None):
        self.xml_url = xml_url        # a JATS file given directly (local or remote): used as is
        self.pmcid = pmcid            # PMCxxxx (PMC OA, pinned S3 version) or PPRxxxx (Europe PMC preprint)
        self.version = version
        self.assets_dir = assets_dir
        self.kp = key_prefix
        self.fig_n = 0
        self.mml_pending: list = []

    # ---------- math ----------
    def math_of(self, el) -> tuple[str, str]:
        """Return (tex, provenance). Prefer author TeX, then MathML alttext, then converted MathML."""
        tm = el.find(".//tex-math")
        if tm is not None and (tm.text or "").strip():
            return strip_texdoc("".join(tm.itertext())), "tex-math"
        mm = el.find(f".//{{{MML}}}math")
        if mm is not None:
            alt = mm.get("alttext")
            if alt:
                return strip_texdoc(alt), "mathml-alttext"
            xml = etree.tostring(mm, encoding="unicode")
            xml = re.sub(r"<(/?)mml:", r"<\1", xml).replace(' xmlns:mml="', ' xmlns="')
            idx = len(self.mml_pending)
            self.mml_pending.append(xml)
            return f"\x02MML{idx}\x02", "mathml-converted"
        g = el.find(".//inline-graphic")
        if g is None:
            g = el.find(".//graphic")
        if g is not None:
            self.doc.notes.append(f"formula only as image: {g.get(XL)} (needs vision transcription)")
            return r"\text{[formula image " + (g.get(XL) or "?") + "]}", "image-only"
        return ws("".join(el.itertext())), "plain-text"

    # ---------- inline ----------
    def inline(self, el, top=True) -> str:
        out = [escape_text(el.text or "")]
        for ch in el:
            out.append(self.inline_child(ch))
            out.append(escape_text(ch.tail or ""))
        return "".join(out)

    def inline_child(self, ch) -> str:
        tag = etree.QName(ch).localname if isinstance(ch.tag, str) else ""
        if tag in BLOCK or not tag:
            return ""  # blocks are handled by the block splitter; comments/PIs dropped
        if tag == "xref" and ch.get("ref-type") == "bibr":
            rids = (ch.get("rid") or "").split()
            self.doc.cite(ws("".join(ch.itertext())), rids, xml_loc(ch))
            return "".join(f"\x00{r}\x00" for r in rids)
        if tag == "xref" and ch.get("ref-type") == "fn":
            return f"[^{ch.get('rid')}]"
        if tag == "inline-formula":
            tex, prov = self.math_of(ch)
            self.prov[prov] = self.prov.get(prov, 0) + 1
            return f"${tex}$"
        inner = self.inline(ch, False)
        if tag == "italic":
            return _wrap("*", inner)
        if tag == "bold":
            return _wrap("**", inner)
        if tag == "sup":
            return f"<sup>{inner}</sup>"
        if tag == "sub":
            return f"<sub>{inner}</sub>"
        if tag == "ext-link":
            href = ch.get(XL) or ""
            return f"[{inner}]({href})" if href.startswith("http") else inner
        if tag == "monospace":
            return "`" + "".join(ch.itertext()) + "`"
        return inner

    def finish_inline(self, s: str) -> str:
        """Turn runs of bibr placeholders into one citation token, expanding printed ranges."""
        order = self.ref_order

        def group(m):
            run = m.group(0)
            ids = re.findall(r"\x00([^\x00]+)\x00", run)
            seps = re.findall(r"\x00[^\x00]+\x00([^\x00]*)(?=\x00)", run)
            keys = [ids[0]]
            for sep, nxt in zip(seps, ids[1:]):
                if re.search(r"[–—-]", sep) and keys[-1] in order and nxt in order:
                    a, b = order.index(keys[-1]), order.index(nxt)
                    keys.extend(order[a + 1:b + 1])
                else:
                    keys.append(nxt)
            return cite_token(keys)
        s = re.sub(r"(?:<sup>)?[\[(]?\x00[^\x00]+\x00(?:\s*(?:[,;–—-]|&#8211;)?\s*\x00[^\x00]+\x00)*[\])]?(?:</sup>)?",
                   group, s)
        return tidy(s)

    # ---------- blocks ----------
    def para(self, p):
        """A <p> may contain display formulas/figures: split around them."""
        buf = [escape_text(p.text or "")]
        ploc = xml_loc(p)

        def flush():
            txt = self.finish_inline("".join(buf))
            if txt:
                self.doc.add("para", text=txt, loc=ploc)
            buf.clear()
        for ch in p:
            tag = etree.QName(ch).localname if isinstance(ch.tag, str) else ""
            if tag in BLOCK:
                flush()
                self.block(ch)
            else:
                buf.append(self.inline_child(ch))
            buf.append(escape_text(ch.tail or ""))
        flush()

    def block(self, el, depth=1):
        if not isinstance(el.tag, str):
            return
        tag = etree.QName(el).localname
        self.doc.cur_loc = xml_loc(el)
        if tag in ("sec", "app", "notes", "glossary", "ack", "bio"):
            if el.find(".//ref-list") is not None and el.find(".//p") is None:
                return  # bibliography wrapper: rendered from the resolved reference list instead
            title = ws("".join(el.findtext("title") or "")) if el.find("title") is not None else ""
            kind, why = ("administrative", f"<{tag}>") if tag in ("ack", "bio") else section_class(title)
            if kind != "content":
                self.doc.exclude(ws(" ".join(el.itertext())), xml_loc(el), kind, f"{why} {title}".strip())
                return
            for ch in el:
                self.block(ch, depth + 1)
        elif tag == "app-group":
            for ch in el:
                self.block(ch, depth)
        elif tag == "title":
            txt = self.finish_inline(self.inline(el, False))
            par = el.getparent()
            number = ws(par.findtext("label") or "").rstrip(".") if par is not None else ""
            if txt:
                self.doc.add("heading", level=min(depth, 5), text=txt, number=number)
        elif tag == "p":
            self.para(el)
        elif tag == "disp-formula":
            tex, prov = self.math_of(el)
            self.prov[prov] = self.prov.get(prov, 0) + 1
            lab = el.findtext("label") or ""
            self.doc.add("math", tex=tex, tag=lab.strip().strip("()"), source_id=el.get("id", ""))
        elif tag in ("fig", "fig-group"):
            self.figure(el)
        elif tag == "table-wrap":
            self.table(el)
        elif tag == "list":
            items = [self.finish_inline(" ".join(self.inline(p, False) for p in li.findall("p")) or self.inline(li, False))
                     for li in el.findall("list-item")]
            self.doc.add("list", ordered=el.get("list-type") in ("order", "arabic"), items=items)
        elif tag in ("disp-quote", "boxed-text"):
            for ch in el:
                self.block(ch, depth)
        elif tag in ("label", "ref-list", "object-id", "sec-meta", "kwd-group"):
            pass
        elif tag == "graphic":
            self.figure(el)
        elif tag == "def-list":
            items = []
            for d in el.findall("def-item"):
                term = self.finish_inline(self.inline(d.find("term"), False)) if d.find("term") is not None else ""
                dd = d.find("def")
                defn = self.finish_inline(" ".join(self.inline(p, False) for p in dd.findall("p"))) if dd is not None else ""
                items.append(f"**{term}**: {defn}" if term else defn)
            if el.find("title") is not None:
                self.block(el.find("title"), depth)
            self.doc.add("list", ordered=False, items=items)
        elif tag in ("preformat", "code"):
            self.doc.add("code", text="".join(el.itertext()).strip("\n"))
        elif tag in ("statement", "alternatives", "fn-group", "array", "verse-group"):
            for ch in el:
                self.block(ch, depth)
        elif tag == "fn":
            pass   # footnotes are collected separately (call sites) or recorded as administrative
        elif tag == "caption":
            for ch in el:
                self.block(ch, depth)
        elif tag in ("supplementary-material", "media"):
            cap = el.find(".//caption")
            txt = self.finish_inline(" ".join(self.inline(x, False) for x in cap)) if cap is not None else ""
            href = el.get(XL) or (el.find(".//media").get(XL) if el.find(".//media") is not None else "")
            label = ws(el.findtext("label") or "")
            self.doc.add("para", text=f"*Supplementary material:* {(label + ' ') if label else ''}{txt} ({href})".strip())
            from ..supplements import supp
            url = self.media.get(href) or self.media.get(href.rsplit(".", 1)[0]) or ""
            self.doc.supplements.append(supp(label or href, url, ws(" ".join(cap.itertext())) if cap is not None else "",
                                             xml_loc(el), href))
        else:
            text = ws(" ".join(el.itertext()))
            if text:   # unknown element: convert its text rather than drop it, and record that
                self.doc.change(f"unhandled JATS element <{tag}> converted as plain paragraph", tag, text[:200])
                self.doc.add("para", text=self.finish_inline(self.inline(el, False)))

    def caption(self, el) -> str:
        cap = el.find("caption")
        if cap is None:
            return ""
        parts = []
        for ch in cap:
            t = self.finish_inline(self.inline(ch, False))
            if etree.QName(ch).localname == "title" and t and not t.endswith("."):
                t += "."
            parts.append(t)
        return " ".join(p for p in parts if p)

    def figure(self, fig):
        label = ws(fig.findtext("label") or "")
        imgs = []
        for g in fig.iter("graphic"):
            href = g.get(XL)
            if not href:
                continue
            url = self.media.get(href) or self.media.get(href.rsplit(".", 1)[0])
            if not url:
                self.doc.notes.append(f"{label}: no open-data media file for {href}")
                continue
            self.fig_n += 1
            name = f"{self.kp}-fig-{self.fig_n}.{url.rsplit('.', 1)[-1]}"
            try:
                body, meta = http_get(url, binary=True)
                if meta["status"] == 200 and body[:4] in (b"\xff\xd8\xff\xe0", b"\xff\xd8\xff\xe1", b"\xff\xd8\xff\xdb", b"\x89PNG", b"GIF8") or body[:3] == b"\xff\xd8\xff":
                    (self.assets_dir / name).write_bytes(body)
                    self.doc.assets.append({"file": name, "url": url, "sha256": meta["sha256"], "loc": xml_loc(g)})
                    self.doc.add_source_file("figure", url, meta["sha256"], "image", label=label)
                    self.used_media.add(url)
                    imgs.append(name)
                else:
                    self.doc.notes.append(f"{label}: artwork not retrieved ({meta['status']} {url})")
            except RuntimeError:
                self.doc.notes.append(f"{label}: artwork not retrieved ({url})")
        self.doc.add("figure", images=imgs, label=label, caption=self.caption(fig), source_id=fig.get("id", ""))

    def table(self, tw):
        label = ws(tw.findtext("label") or "")
        rows = []
        tab = tw.find(".//table")
        if tab is not None:
            for tr in tab.iter("tr"):
                head = tr.getparent() is not None and etree.QName(tr.getparent()).localname == "thead"
                cells = []
                for c in tr:
                    if not isinstance(c.tag, str) or etree.QName(c).localname not in ("td", "th"):
                        continue
                    txt = self.finish_inline(self.inline(c, False))
                    cells.append(cell(txt, c.get("rowspan"), c.get("colspan"),
                                      head or etree.QName(c).localname == "th"))
                if cells:
                    rows.append(cells)
        foot = tw.find("table-wrap-foot")
        note = self.finish_inline(" ".join(self.inline(p, False) for p in foot.iter("p"))) if foot is not None else ""
        if rows:
            add_table(self.doc, rows, label, self.caption(tw), note, source_id=tw.get("id", ""))
            return
        img = None
        g = tw.find(".//graphic")
        if g is not None:
            url = self.media.get(g.get(XL) or "") or self.media.get((g.get(XL) or "").rsplit(".", 1)[0])
            if url:
                img = url
        self.doc.notes.append(f"{label}: table only as image" + ("" if img else " (image not available)"))
        self.doc.add("table", md="", label=label, caption=self.caption(tw), note=note,
                     source_id=tw.get("id", ""), image_url=img)

    def references(self, back):
        for ref in back.iter("ref"):
            rid = ref.get("id")
            cit = None
            for nm in ("element-citation", "mixed-citation", "nlm-citation"):
                cit = ref.find(f".//{nm}")
                if cit is not None:
                    break
            if cit is None:
                continue
            src = ref.find(".//mixed-citation")
            src = src if src is not None else cit
            # Printed string without the machine identifiers JATS appends (pub-id).
            raw = tidy(" ".join(t for el in [src] for t in _text_no_pubid(el)))
            authors = []
            for n in cit.iter("name"):
                authors.append({"family": ws(n.findtext("surname") or ""), "given": ws(n.findtext("given-names") or "")})
            for c in cit.iter("collab"):
                authors.append({"literal": ws("".join(c.itertext()))})
            f = {"authors": authors,
                 "title": ws("".join(cit.find("article-title").itertext())) if cit.find("article-title") is not None
                 else ws("".join(cit.find("chapter-title").itertext())) if cit.find("chapter-title") is not None else "",
                 "container": ws("".join(cit.find("source").itertext())) if cit.find("source") is not None else "",
                 "year": ws(cit.findtext("year") or ""), "volume": ws(cit.findtext("volume") or ""),
                 "first_page": ws(cit.findtext("fpage") or cit.findtext("elocation-id") or ""),
                 "last_page": ws(cit.findtext("lpage") or ""), "type": cit.get("publication-type", "")}
            ids = {}
            for pid in cit.iter("pub-id"):
                t = pid.get("pub-id-type")
                if t in ("doi", "pmid", "pmcid", "arxiv"):
                    ids[t] = ws(pid.text or "")
            for el in cit.iter("ext-link"):
                ids.setdefault("url", el.get(XL))
            if "doi" not in ids:
                m = re.search(r"\b10\.\d{4,9}/[^\s,;]+[^\s,;.)]", raw)
                if m:
                    ids["doi"] = m.group(0)
            self.doc.refs[rid] = Ref(rid, raw, f, ids, loc=xml_loc(ref))

    def pmc_media(self) -> dict:
        """Figure/supplement files of the pinned PMC OA version, by file name and stem."""
        out = {}
        if self.xml_url and self.xml_url.startswith("file://"):   # supplied JATS: media next to the XML
            d = Path(self.xml_url[len("file://"):]).parent
            for fp in d.iterdir():
                if fp.is_file() and fp.suffix.lower() in (".jpg", ".jpeg", ".png", ".gif", ".tif", ".tiff", ".pdf",
                                                          ".docx", ".xlsx", ".csv", ".zip", ".mp4", ".txt"):
                    out[fp.name] = out[fp.stem] = fp.resolve().as_uri()
        for f in (self.oa or {}).get("files", []):
            if f["role"] == "media":
                out[f["name"]] = f["url"]
                out[f["name"].rsplit(".", 1)[0]] = f["url"]
        return out

    def convert(self) -> Doc:
        from ..sources import pmc_record
        self.oa = pmc_record(self.pmcid, self.version) if self.pmcid.startswith("PMC") and not self.xml_url else None
        xml = next((f for f in (self.oa or {}).get("files", []) if f["role"] == "article_xml"), None)
        if self.xml_url:
            url, fmt = self.xml_url, "JATS XML (supplied file)"
        elif xml:     # the exact PMC OA version: XML, PDF, figures and supplements share it
            url, fmt = xml["url"], f"JATS XML (PMC OA {self.oa['prefix']})"
        else:       # preprint (PPR) or no S3 record: Europe PMC's current full text, unversioned
            url, fmt = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{self.pmcid}/fullTextXML", \
                "JATS XML (Europe PMC, unversioned)"
        body, info = http_get(url, ttl_days=365)
        if info["status"] != 200 or b"<article" not in body[:5000]:
            raise RuntimeError(f"no JATS full text for {self.pmcid}")
        root = etree.fromstring(body)
        am = root.find(".//article-meta")
        jm = root.find(".//journal-meta")
        authors = []
        for c in am.findall(".//contrib[@contrib-type='author']"):
            n = c.find("name")
            if n is not None:
                authors.append(ws(f"{n.findtext('given-names') or ''} {n.findtext('surname') or ''}"))
            elif c.find("collab") is not None:
                authors.append(ws("".join(c.find("collab").itertext())))
        date = None
        for pt in ("epub", "pub", "ppub", "collection"):
            d = am.find(f"pub-date[@pub-type='{pt}']") or am.find(f"pub-date[@date-type='{pt}']")
            if d is not None and d.findtext("year"):
                y, mth, dd = d.findtext("year"), d.findtext("month"), d.findtext("day")
                date = "-".join(x.zfill(2) for x in (y, mth, dd) if x)
                break
        lic = am.find(".//license")
        self.doc = Doc(
            route="jats",
            source={"url": url, "sha256": info["sha256"], "retrieved": time.strftime("%Y-%m-%d"),
                    "format": fmt, "edition": self.oa["prefix"] if self.oa else None,
                    "license": (lic.get(XL) if lic is not None else None) or
                    (ws(" ".join(lic.itertext()))[:200] if lic is not None else None)},
            meta={"title": ws("".join(am.find(".//article-title").itertext())), "authors": authors,
                  "date": date, "venue": ws(jm.findtext(".//journal-title") or ""),
                  "volume": am.findtext("volume"), "doi": am.findtext("article-id[@pub-id-type='doi']"),
                  "pmcid": self.pmcid,
                  "keywords": [ws("".join(k.itertext())) for k in am.iter("kwd")]},
        )
        self.doc.add_source_file("article", url, info["sha256"], "application/xml; " + fmt,
                                 retrieved=time.strftime("%Y-%m-%d"), parser="JatsConverter",
                                 version=self.oa["prefix"] if self.oa else None,
                                 md5_published=xml["md5"] if xml else None)
        if not xml:
            self.doc.notes.append("source is Europe PMC's current full text (no versioned PMC OA record)")
        pdf = next((f for f in (self.oa or {}).get("files", []) if f["role"] == "article_pdf"), None)
        if pdf:
            self.doc.source["matching_pdf"] = pdf["url"]
        self.prov = {}
        self.used_media = set()
        self.media = self.pmc_media()
        if (self.oa or {}).get("license_code"):
            self.doc.source["license_code"] = self.oa["license_code"]
        back = root.find("back")
        # ref-list normally sits in <back>, but Europe PMC sometimes nests it in a body <sec>.
        self.ref_order = [r.get("id") for rl in root.iter("ref-list") for r in rl.iter("ref")]
        for rl in root.iter("ref-list"):
            self.references(rl)
        self.doc.inventory = {
            "disp_formulas": len(root.findall(".//body//disp-formula")),
            "inline_formulas": len(root.findall(".//body//inline-formula")),
            "figures": len(root.findall(".//fig")), "tables": len(root.findall(".//table-wrap")),
            "refs": len(self.ref_order), "bibr_xrefs": len(root.findall(".//xref[@ref-type='bibr']")),
        }
        for ab in am.findall("abstract"):
            kind = ab.get("abstract-type")
            self.doc.cur_loc = xml_loc(ab)
            name = {None: "Abstract", "toc": "Table of contents summary", "graphical": "Graphical abstract"}.get(
                kind, (kind or "").replace("-", " ").title())
            self.doc.add("heading", level=2, text=name)
            for ch in ab:
                if isinstance(ch.tag, str) and etree.QName(ch).localname == "title":
                    continue     # the abstract's own title duplicates the heading above
                self.block(ch, 2)
        body_el = root.find("body")
        if body_el is not None:
            for ch in body_el:
                self.block(ch, 1)
        # Methods/appendices sometimes sit in <back><sec>
        if back is not None:
            for sec in back:
                if isinstance(sec.tag, str) and etree.QName(sec).localname in (
                        "sec", "app-group", "app", "notes", "glossary", "ack", "bio"):
                    self.block(sec, 1)
            called = {x.get("rid") for x in root.iter("xref") if x.get("ref-type") == "fn"}
            for fn in back.iter("fn"):
                txt = tidy(" ".join(self.inline(p, False) for p in fn.iter("p")))
                if fn.get("id") and fn.get("id") in called:
                    self.doc.footnotes[fn.get("id")] = txt
                else:   # no call site in the text: author notes, contributions, conflicts → record
                    self.doc.exclude(txt, xml_loc(fn), "administrative",
                                     f"footnote without a call site (fn-type={fn.get('fn-type')})")
        # Resolve deferred MathML conversions in one Node call.
        if self.mml_pending:
            conv = mathml_to_latex(self.mml_pending)
            def sub(s):
                return re.sub(r"\x02MML(\d+)\x02", lambda m: conv[int(m.group(1))] or r"\text{[unconverted MathML]}", s)
            for b in self.doc.blocks:
                for k in ("text", "tex", "caption", "md", "note"):
                    if isinstance(b.get(k), str):
                        b[k] = sub(b[k])
                if b.get("items"):
                    b["items"] = [sub(i) for i in b["items"]]
        self.doc.inventory["math_provenance"] = self.prov
        # Files in the PMC OA package that the XML never references are supplements too.
        from ..supplements import supp
        listed = {x["url"] for x in self.doc.supplements} | self.used_media
        for f in (self.oa or {}).get("files", []):
            if f["role"] == "media" and f["url"] not in listed and not re.search(r"\.(jpe?g|png|gif|tiff?)$", f["name"], re.I):
                self.doc.supplements.append(supp(f["name"], f["url"], "file in the PMC OA package (not referenced by the XML)"))
        # Text accounting over everything the article holds (math markup excluded: it is TeX here).
        import copy
        acc = []
        for part in [*am.findall("abstract"), root.find("body"), back]:
            if part is None:
                continue
            c = copy.deepcopy(part)
            drop = list(c.iter(f"{{{MML}}}math", "tex-math", "object-id", "pub-id"))
            # citation-alternatives: count the printed (mixed) citation once, not its structured twin
            drop += [e for ca in c.iter("citation-alternatives") if ca.find("mixed-citation") is not None
                     for e in ca if etree.QName(e).localname != "mixed-citation"]
            for m in drop:
                m.getparent().remove(m) if m.getparent() is not None else None
            acc.append(" ".join(c.itertext()))
        self.doc.inventory["text_accounting"] = text_accounting(" ".join(acc), self.doc)
        return self.doc


def _wrap(mark, inner):
    if not inner.strip():
        return inner
    lead = inner[: len(inner) - len(inner.lstrip())]
    trail = inner[len(inner.rstrip()):]
    return f"{lead}{mark}{inner.strip()}{mark}{trail}"


def _text_no_pubid(el):
    if el.text:
        yield el.text
    for ch in el:
        if isinstance(ch.tag, str) and etree.QName(ch).localname not in ("pub-id", "comment"):
            yield from _text_no_pubid(ch)
        if ch.tail:
            yield ch.tail
