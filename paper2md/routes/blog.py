"""Blog / web article HTML → Doc.

Math is taken from the TeX the page ships to its renderer (raw $..$ for MathJax, KaTeX
annotations, MathJax <script type="math/tex">, Distill <d-math>), never from rendered glyphs.
Citations come from <d-cite> + bibliography, or from links to scholarly hosts.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, NavigableString, Tag

from ..htmlinline import tidy
from ..model import Doc, Ref, cite_token
from ..traverse import classify_html, section_class, text_accounting
from ..tables import add_table, cell, span_of
from ..util import bs_loc, http_get, ws

SCHOLARLY = re.compile(r"(arxiv\.org/(abs|pdf)/|doi\.org/|openreview\.net/(forum|pdf)|proceedings\.(mlr\.press|neurips\.cc)|"
                       r"papers\.nips\.cc|biorxiv\.org/content|ncbi\.nlm\.nih\.gov/pmc|aclanthology\.org|"
                       r"nature\.com/articles|science\.org/doi|openaccess\.thecvf\.com|jmlr\.org/papers|"
                       r"dl\.acm\.org/doi|ieeexplore\.ieee\.org|pnas\.org/doi|cell\.com/)", re.I)


def norm_url(u: str) -> str:
    u = u.strip()
    m = re.search(r"arxiv\.org/(?:abs|pdf)/([^\s?#]+?)(?:v\d+)?(?:\.pdf)?(?:[?#].*)?$", u)
    if m:
        return "arxiv:" + m.group(1)
    m = re.search(r"doi\.org/(10\.[^\s?#]+)", u)
    if m:
        return "doi:" + m.group(1).lower()
    m = re.search(r"openreview\.net/(?:forum|pdf)\?id=([\w-]+)", u)
    if m:
        return "openreview:" + m.group(1)
    p = urlparse(u)
    return (p.netloc.lower().removeprefix("www.") + p.path.rstrip("/")).lower()


def ids_from_url(u: str) -> dict:
    n = norm_url(u)
    ids = {"url": u}
    if n.startswith("arxiv:"):
        ids["arxiv"] = n[6:]
    elif n.startswith("doi:"):
        ids["doi"] = n[4:]
    m = re.search(r"biorxiv\.org/content/(10\.1101/[\d.]+)", u)
    if m:
        ids["doi"] = m.group(1)
    return ids


# ---------------- BibTeX (minimal, brace-aware) ----------------
def parse_bibtex(text: str) -> dict[str, dict]:
    out = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        typ, key = m.group(1).lower(), m.group(2)
        i, depth, start = m.end(), 1, m.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        body = text[start:i - 1]
        fields, j = {"ENTRYTYPE": typ}, 0
        for fm in re.finditer(r"(\w+)\s*=\s*", body):
            if fm.start() < j:
                continue
            k, j = fm.group(1).lower(), fm.end()
            if j < len(body) and body[j] in "{\"":
                close = "}" if body[j] == "{" else "\""
                d, s = 0, j
                while j < len(body):
                    c = body[j]
                    if c == "{":
                        d += 1
                    elif c == "}":
                        d -= 1
                    if (close == "}" and d == 0 and c == "}") or (close == "\"" and c == "\"" and j > s and d == 0):
                        break
                    j += 1
                val = body[s + 1:j]
                j += 1
            else:
                e = body.find(",", j)
                e = len(body) if e < 0 else e
                val, j = body[j:e], e
            fields[k] = ws(val.replace("{", "").replace("}", ""))
        out[key] = fields
    return out


def bib_to_ref(key: str, f: dict) -> Ref:
    authors = []
    for a in re.split(r"\s+and\s+", f.get("author", "")):
        a = a.strip()
        if not a:
            continue
        if "," in a:
            fam, giv = a.split(",", 1)
        else:
            parts = a.split()
            fam, giv = parts[-1], " ".join(parts[:-1])
        authors.append({"family": fam.strip(), "given": giv.strip()})
    venue = f.get("journal") or f.get("booktitle") or f.get("publisher") or ""
    raw = "; ".join(x for x in [f.get("author", ""), f.get("title", ""), venue, f.get("year", "")] if x)
    ids = {}
    if f.get("doi"):
        ids["doi"] = f["doi"]
    if f.get("url"):
        ids.update({k: v for k, v in ids_from_url(f["url"]).items() if k not in ids})
    ep = f.get("eprint") or ""
    m = re.search(r"(\d{4}\.\d{4,5})", ep + " " + f.get("journal", "") + " " + f.get("url", ""))
    if m:
        ids.setdefault("arxiv", m.group(1))
    return Ref(key, raw, {"authors": authors, "title": f.get("title", ""), "container": venue,
                          "year": f.get("year", ""), "volume": f.get("volume", ""),
                          "first_page": (f.get("pages", "").split("-")[0]), "type": f.get("ENTRYTYPE", "")}, ids)


# ---------------- math in raw text ----------------
MATH_SPAN = re.compile(r"(\$\$.+?\$\$|\\\[.+?\\\]|\\\(.+?\\\)|(?<![\\$])\$(?!\s)[^$\n]+?(?<![\s\\])\$(?!\d))", re.S)


def split_math(s: str):
    """Yield (is_math, display, text)."""
    pos = 0
    for m in MATH_SPAN.finditer(s):
        if m.start() > pos:
            yield False, False, s[pos:m.start()]
        t = m.group(0)
        if t.startswith("$$"):
            yield True, True, t[2:-2]
        elif t.startswith("\\["):
            yield True, True, t[2:-2]
        elif t.startswith("\\("):
            yield True, False, t[2:-2]
        else:
            yield True, False, t[1:-1]
        pos = m.end()
    if pos < len(s):
        yield False, False, s[pos:]


def esc_prose(t: str) -> str:
    t = t.replace("*", r"\*").replace("[[", r"\[\[")
    t = re.sub(r"(?<=\s)_|^_|_(?=\s)", r"\\_", t)
    return t.replace("\x05", "*")


def clean_tex(t: str) -> str:
    t = re.sub(r"\\begin\{(equation|equation\*)\}(.*?)\\end\{\1\}", r"\2", t, flags=re.S)
    return re.sub(r"\s*\n\s*", " ", t).strip()


# Custom elements that carry text/markup the converter reads (not dynamic artwork).
TEXT_ELEMENTS = {"d-cite", "d-footnote", "d-math", "d-appendix", "d-front-matter", "d-title", "d-byline",
                 "d-article", "d-contents", "d-bibliography", "d-code", "d-footnote-list", "d-citation-list",
                 "mjx-container", "d-hover-box"}


def is_dynamic(el) -> bool:
    n = el.name or ""
    return n in ("svg", "canvas", "iframe", "video", "object", "embed") or ("-" in n and n not in TEXT_ELEMENTS)


def is_icon(el) -> bool:
    """Small decorative SVGs (icons, arrows, logos in links/buttons) are furniture."""
    def num(v):
        try:
            return float(re.sub(r"[^0-9.]", "", v or "") or 0)
        except ValueError:
            return 0
    w, h = num(el.get("width")), num(el.get("height"))
    if el.find_parent(["a", "button"]) is not None:
        return True
    return el.name == "svg" and ((0 < w <= 48 and 0 < h <= 48) or (not w and not h and len(el.find_all(True)) < 4))


class BlogConverter:
    def __init__(self, url: str, assets_dir, key_prefix: str):
        self.url = url
        self.assets_dir = assets_dir
        self.kp = key_prefix
        self.fig_n = 0
        self.fn_n = 0

    # Inline conversion with raw TeX preserved; returns text containing \x03-delimited math.
    def inline(self, node) -> str:
        out = []
        for ch in node.children:
            if isinstance(ch, NavigableString):
                if ch.__class__.__name__ in ("Comment", "Doctype"):
                    continue
                out.append(str(ch))
                continue
            if not isinstance(ch, Tag):
                continue
            n, cls = ch.name, " ".join(ch.get("class") or [])
            if n in ("script",) and "math/tex" in (ch.get("type") or ""):
                disp = "mode=display" in ch.get("type")
                out.append(("$$" if disp else "$") + ch.get_text() + ("$$" if disp else "$"))
            elif n in ("script", "style", "noscript", "button", "svg", "d-contents", "nav"):
                continue
            elif "katex" in cls.split() or "katex-display" in cls.split():
                ann = ch.find("annotation", encoding="application/x-tex")
                if ann:
                    disp = "katex-display" in cls or ch.find_parent(class_="katex-display") is not None
                    out.append(("$$" if disp else "$") + ann.get_text() + ("$$" if disp else "$"))
            elif "MathJax" in cls or n == "mjx-container":
                continue  # rendered output; the TeX source is in a sibling script
            elif n == "d-math":
                disp = ch.has_attr("block")
                out.append(("$$" if disp else "$") + ch.get_text() + ("$$" if disp else "$"))
            elif n == "d-cite":
                keys = [k.strip() for k in (ch.get("key") or "").split(",") if k.strip()]
                self.doc.cite(f"<d-cite key={ch.get('key')}>", keys, bs_loc(ch))
                out.append(cite_token(keys))
            elif n == "d-footnote":
                self.fn_n += 1
                self.doc.footnotes[f"fn{self.fn_n}"] = self.finish(self.inline(ch))
                out.append(f"[^fn{self.fn_n}]")
            elif n == "a" and (ch.get("aria-hidden") == "true" or ch.has_attr("hidden") or
                               {"anchor", "headerlink", "header-anchor", "anchor-link"} & set(ch.get("class") or [])):
                continue  # heading permalink, not content
            elif n == "a" and ch.get("href"):
                href = urljoin(self.url, ch["href"])
                inner = self.inline(ch)
                if SCHOLARLY.search(href):
                    key = "url:" + norm_url(href)
                    if key not in self.doc.refs:
                        self.doc.refs[key] = Ref(key, ws(ch.get_text()) + " <" + href + ">", {}, ids_from_url(href),
                                                 loc=bs_loc(ch))
                    self.doc.cite(ws(ch.get_text()) + " <" + href + ">", [key], bs_loc(ch))
                    out.append(inner + cite_token([key]))
                elif href.startswith("http") and ws(inner):
                    out.append(f"[{ws(inner)}]({href})")
                else:
                    out.append(inner)
            elif n in ("em", "i"):
                out.append(self._wrap("\x05", self.inline(ch)))
            elif n in ("strong", "b"):
                out.append(self._wrap("\x05\x05", self.inline(ch)))
            elif n == "code":
                out.append("`" + ch.get_text() + "`")
            elif n in ("sup", "sub"):
                out.append(f"<{n}>{self.inline(ch).strip()}</{n}>")
            elif n == "br":
                out.append(" ")
            else:
                out.append(self.inline(ch))
        return "".join(out)

    @staticmethod
    def _wrap(mark, inner):
        if not inner.strip():
            return inner
        return f"{mark}{inner.strip()}{mark}"

    def finish(self, s: str, as_blocks=False):
        """Normalise math delimiters and escape prose. Optionally return [(kind, text)] splitting display math."""
        parts = []
        for is_math, disp, t in split_math(s):
            if is_math:
                tex = clean_tex(t)
                if re.sub(r"\s+", "", tex) != re.sub(r"\s+", "", t):
                    self.doc.change("equation environment unwrapped for display math", t, tex)
                parts.append(("math" if disp else "imath", tex))
            else:
                parts.append(("text", esc_prose(re.sub(r"\s+", " ", t))))
        if self.dollar_dollar_inline:
            # kramdown convention: $$..$$ inside running text is inline math
            has_text = any(k == "text" and v.strip() for k, v in parts)
            if has_text:
                parts = [("imath", v) if k == "math" else (k, v) for k, v in parts]
        if not as_blocks:
            return tidy("".join(f"${v}$" if k in ("imath", "math") else v for k, v in parts)).replace("\x05", "*")
        blocks, buf = [], []
        for k, v in parts:
            if k == "math":
                if "".join(buf).strip():
                    blocks.append(("para", tidy("".join(buf))))
                buf = []
                blocks.append(("math", v))
            else:
                buf.append(f"${v}$" if k == "imath" else v)
        if "".join(buf).strip():
            blocks.append(("para", tidy("".join(buf))))
        return blocks

    def emit_text(self, node):
        for kind, v in self.finish(self.inline(node), as_blocks=True):
            if kind == "math":
                tag = ""
                m = re.search(r"\\tag\{([^}]*)\}", v)
                if m:
                    tag, v = m.group(1), v.replace(m.group(0), "").strip()
                self.doc.add("math", tex=v, tag=tag)
            else:
                self.doc.add("para", text=v)

    def figure(self, node):
        imgs = []
        for im in node.find_all("img") if node.name != "img" else [node]:
            src = im.get("src") or im.get("data-src")
            if not src or src.startswith("data:"):
                continue
            url = urljoin(self.url, src)
            self.fig_n += 1
            ext = re.sub(r"[^a-z]", "", url.rsplit(".", 1)[-1].lower())[:4] or "png"
            name = f"{self.kp}-fig-{self.fig_n}.{ext}"
            try:
                body, meta = http_get(url, binary=True)
                if meta["status"] == 200:
                    (self.assets_dir / name).write_bytes(body)
                    self.doc.assets.append({"file": name, "url": url, "sha256": meta["sha256"], "loc": bs_loc(im)})
                    imgs.append(name)
            except RuntimeError:
                self.doc.notes.append(f"image not retrieved: {url}")
        cap = node.find("figcaption") if node.name != "img" else None
        caption = self.finish(self.inline(cap)) if cap else ws(node.get("alt", "")) if node.name == "img" else ""
        dyn = None
        if not imgs and node.name != "img":
            dyn = next((e for e in [node, *node.find_all(True)] if is_dynamic(e) and not is_icon(e)), None)
            if dyn is None:      # a container the page fills with JavaScript (empty in static HTML)
                body = [c for c in node.children if isinstance(c, Tag)
                        and c.name not in ("figcaption", "script", "style", "noscript")]
                if body and not ws(" ".join(c.get_text(" ") for c in body)):
                    dyn = body[0]
        if imgs or caption or dyn is not None:
            b = self.doc.add("figure", images=imgs, label="", caption=caption)
            if dyn is not None:
                b["dynamic"] = self.target(dyn if dyn.get("id") else node)

    @staticmethod
    def target(el) -> dict:
        loc = bs_loc(el)
        return {"css": f"[id='{el['id']}']" if el.get("id") else None, "xpath": loc["xpath"], "tag": el.name}

    def snapshot_dynamic(self):
        """Static PNG snapshots of dynamic figures from one headless-browser load of the page."""
        from ..snapshot import snapshot
        from ..util import CACHE, sha256_bytes
        blocks = [b for b in self.doc.blocks if b.get("dynamic")]
        if not blocks:
            return
        work = CACHE / "snapshots" / sha256_bytes(self.url.encode())[:16]
        work.mkdir(parents=True, exist_ok=True)
        targets = [dict(b["dynamic"], id=str(k), file=f"dyn-{k}.png") for k, b in enumerate(blocks)]
        try:
            res = snapshot(self.url, work, targets)["results"]
        except Exception as e:  # browser missing or page failed: recorded, conversion continues
            self.doc.notes.append(f"dynamic figures not captured: {type(e).__name__}: {e}"[:200])
            return
        for k, b in enumerate(blocks):
            r = res.get(str(k), {})
            if not r.get("ok"):
                self.doc.notes.append(f"dynamic figure ({b['dynamic']['tag']}) not captured: {r.get('error')}")
                continue
            self.fig_n += 1
            name = f"{self.kp}-fig-{self.fig_n}.png"
            body = (work / r["file"]).read_bytes()
            (self.assets_dir / name).write_bytes(body)
            sha = sha256_bytes(body)
            b["images"] = [name]
            self.doc.assets.append({"file": name, "url": self.url, "sha256": sha, "loc": b.get("loc"),
                                    "snapshot": {"selector": b["dynamic"], "size_css_px": [r["width"], r["height"]],
                                                 "device_scale": 2}})
            self.doc.change("static snapshot of dynamic content", b["dynamic"]["tag"], name, b.get("loc"),
                            evidence=f"rendered in headless Chrome from {self.url}; interactive behaviour not "
                                     "preserved (live page is the source)", sha256=sha)

    def walk(self, node, base_level):
        for ch in node.children:
            if self.walk_one(ch, node, base_level):
                return True
        return False

    def appendix(self, node, base_level):
        """d-appendix and similar end matter: sections are converted or recorded by their title."""
        mode = ("content", "")
        for ch in node.children:
            if isinstance(ch, Tag) and re.fullmatch(r"h[1-6]", ch.name):
                mode = section_class(ch.get_text(" "))
            if mode[0] != "content":
                t = ws(ch.get_text(" ")) if isinstance(ch, Tag) else ws(str(ch))
                if t:
                    self.doc.exclude(t, bs_loc(ch) if isinstance(ch, Tag) else bs_loc(node),
                                     mode[0], "appendix " + mode[1])
                continue
            if isinstance(ch, Tag) and re.fullmatch(r"h[1-6]", ch.name):
                txt = self.finish(self.inline(ch)).rstrip("#").strip()
                if txt:
                    self.doc.cur_loc = bs_loc(ch)
                    self.doc.add("heading", level=min(6, max(2, int(ch.name[1]) - base_level + 2)), text=txt)
                continue
            self.walk_one(ch, node, base_level)

    def walk_one(self, ch, node, base_level):
        if isinstance(ch, NavigableString):
            if ch.__class__.__name__ in ("Comment", "Doctype"):
                if ws(str(ch)):
                    self.doc.exclude(ws(str(ch)), bs_loc(node), "furniture", "HTML comment (not displayed)")
                return False
            if ws(str(ch)):
                self.doc.cur_loc = dict(bs_loc(node), text_node=True)
                self.emit_text_str(str(ch))
            return False
        if not isinstance(ch, Tag):
            return False
        n = ch.name
        self.doc.cur_loc = bs_loc(ch)
        kind, why = classify_html(ch)
        if kind != "content":
            t = ws(ch.get_text(" "))
            if t and n not in ("script", "style"):
                self.doc.exclude(t, bs_loc(ch), kind, f"<{n}>: {why}")
            return False
        if n == "d-appendix":
            self.appendix(ch, base_level)
            return False
        if is_dynamic(ch):
            if is_icon(ch):
                self.doc.exclude(f"<{n}> icon", bs_loc(ch), "furniture", "decorative icon")
            elif not (ch.name in TEXT_ELEMENTS) and not ch.find(["p", "h2", "h3", "h4"]):
                b = self.doc.add("figure", images=[], label="", caption="")
                b["dynamic"] = self.target(ch)
                return False
        if re.fullmatch(r"h[1-6]", n):
            txt = self.finish(self.inline(ch)).rstrip("#").strip()
            if re.fullmatch(r"(references?|bibliography|citation|cite as|citations?)", txt.lower()):
                self.stop_at = ch
                return True
            lvl = min(6, max(2, int(n[1]) - base_level + 2))
            if txt:
                self.doc.add("heading", level=lvl, text=txt)
            return False
        if n == "p":
            self.emit_text(ch)
            return False
        if n in ("ul", "ol"):
            items = [self.finish(self.inline(li)) for li in ch.find_all("li", recursive=False)]
            self.doc.add("list", ordered=n == "ol", items=items)
            return False
        if n in ("figure", "img"):
            self.figure(ch)
            return False
        if n == "pre":
            self.doc.add("code", text=ch.get_text().rstrip("\n"))
            return False
        if n == "table":
            rows = []
            for tr in ch.find_all("tr"):
                head = tr.find_parent("thead") is not None
                cells = [cell(self.finish(self.inline(c)), span_of(c, "rowspan"), span_of(c, "colspan"),
                              head or c.name == "th") for c in tr.find_all(["td", "th"], recursive=False)]
                if cells:
                    rows.append(cells)
            cap = ch.find("caption")
            if rows:
                add_table(self.doc, rows, "", self.finish(self.inline(cap)) if cap else "")
            return False
        if n == "blockquote":
            for kind, v in self.finish(self.inline(ch), as_blocks=True):
                self.doc.add("para", text="> " + v) if kind == "para" else self.doc.add("math", tex=v, tag="")
            return False
        return self.walk(ch, base_level)

    def emit_text_str(self, s):
        for kind, v in self.finish(s, as_blocks=True):
            if kind == "math":
                self.doc.add("math", tex=v, tag="")
            else:
                self.doc.add("para", text=v)

    def reference_section(self, head: Tag):
        """Parse a trailing 'References' list; attach printed strings to link refs; keep uncited ones."""
        for el in head.find_all_next(["p", "li"]):
            txt = ws(el.get_text(" "))
            if not txt or len(txt) < 15:
                continue
            links = [urljoin(self.url, a["href"]) for a in el.find_all("a", href=True)]
            key = None
            for u in links:
                k = "url:" + norm_url(u)
                if k in self.doc.refs:
                    key = k
                    break
            raw = re.sub(r"^\[\d+\]\s*", "", txt)
            if key:
                self.doc.refs[key].raw = raw
                self.doc.refs[key].fields["printed"] = True
            else:
                key = f"list:{len(self.doc.refs) + 1}"
                ids = ids_from_url(links[0]) if links else {}
                self.doc.refs[key] = Ref(key, raw, {"uncited": True}, ids, loc=bs_loc(el))

    def convert(self) -> Doc:
        body, info = http_get(self.url, ttl_days=365)
        soup = BeautifulSoup(body, "lxml")

        def meta(*names):
            for nm in names:
                t = soup.find("meta", attrs={"property": nm}) or soup.find("meta", attrs={"name": nm})
                if t and t.get("content"):
                    return ws(t["content"])
            return None
        title = meta("og:title", "citation_title") or ws((soup.find("h1") or soup.title).get_text())
        authors = [ws(t["content"]) for t in soup.find_all("meta", attrs={"name": re.compile("^(author|citation_author)$")})]
        date = (meta("article:published_time", "citation_publication_date", "citation_date") or "")[:10]
        fm = soup.find("d-front-matter")
        if fm and fm.find("script"):
            try:
                j = json.loads(fm.find("script").get_text())
                title = j.get("title", title)
                authors = [a.get("author") for a in j.get("authors", []) if a.get("author")] or authors
                pd = j.get("publishedDate") or j.get("published")
                if pd:
                    for fmt in ("%Y-%m-%d", "%B %d, %Y", "%b %d, %Y", "%Y/%m/%d"):
                        try:
                            date = time.strftime("%Y-%m-%d", time.strptime(
                                pd.strip()[:10] if fmt in ("%Y-%m-%d", "%Y/%m/%d") else pd.strip(), fmt))
                            break
                        except ValueError:
                            continue
            except json.JSONDecodeError:
                pass
        if not date:
            t = soup.find("time")
            date = (t.get("datetime") or ws(t.get_text())) [:10] if t else None
        if not date:
            m = re.search(r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
                          r" (\d{1,2}), (\d{4})", soup.get_text(" "))
            if m:
                date = time.strftime("%Y-%m-%d", time.strptime(m.group(0), "%B %d, %Y"))
                self.doc_date_note = "date parsed from visible page text"
        if date:
            date = date.replace("/", "-")
        self.doc = Doc(route="blog_html",
                       source={"url": info["url"], "sha256": info["sha256"], "retrieved": time.strftime("%Y-%m-%d"),
                               "format": "HTML (static fetch)"},
                       meta={"title": title, "authors": authors, "date": date, "venue": urlparse(self.url).netloc,
                             "source_url": self.url})
        self.doc.add_source_file("article", info["url"], info["sha256"], "text/html (static fetch)",
                                 retrieved=time.strftime("%Y-%m-%d"), parser="BlogConverter")
        # Bibliography for <d-cite>
        bib = {}
        db = soup.find("d-bibliography")
        if db is not None:
            sc = db.find("script")
            if sc and "json" in (sc.get("type") or ""):
                for key, f in json.loads(sc.get_text()):
                    f = {k.lower(): (v if isinstance(v, str) else str(v)) for k, v in f.items()}
                    f.setdefault("ENTRYTYPE", f.get("type", ""))
                    bib[key] = f
            elif sc and sc.get_text().strip():
                bib = parse_bibtex(sc.get_text())
            elif db.get("src"):
                bib = parse_bibtex(http_get(urljoin(self.url, db["src"]))[0].decode("utf-8", "replace"))
        main = (soup.find("d-article") or soup.find(class_="post-content") or soup.find("article")
                or soup.find("main") or soup.body)
        self.dollar_dollar_inline = soup.find("d-article") is not None and "$$" in str(main) and not soup.find("d-math")
        hs = [int(h.name[1]) for h in main.find_all(re.compile("^h[1-6]$"))]
        base = min(hs) if hs else 2
        self.stop_at = None
        self.walk(main, base)
        self.snapshot_dynamic()
        if self.stop_at is not None:
            self.reference_section(self.stop_at)
            self.doc.notes.append("trailing References/Citation section parsed into refs and removed from body")
        # d-cite keys → refs
        used = {k for b in self.doc.blocks for k in re.findall(r"⟦c:([^⟧]+)⟧", json.dumps(b, ensure_ascii=False))}
        used = {x for g in used for x in g.split("|")}
        for k in sorted(used):
            if k in self.doc.refs:
                continue
            if k in bib:
                self.doc.refs[k] = bib_to_ref(k, bib[k])
            else:
                self.doc.refs[k] = Ref(k, k, {}, {})
                self.doc.notes.append(f"d-cite key without bibliography entry: {k}")
        self.doc.inventory = {
            "raw_tex_spans": len(MATH_SPAN.findall(" ".join(t for t in main.find_all(string=True)
                                                            if t.parent.name not in ("script", "style")))),
            "d_cite": len(main.find_all("d-cite")),
            "katex_nodes": len(main.select(".katex")),
            "images": len(main.find_all("img")),
            "scholarly_links": sum(1 for a in main.find_all("a", href=True) if SCHOLARLY.search(a["href"])),
        }
        from ..supplements import supp
        host = urlparse(self.url).netloc
        for a in main.find_all("a", href=True):
            u = urljoin(self.url, a["href"])
            if urlparse(u).netloc == host and urlparse(u).path.lower().endswith(".pdf"):
                self.doc.supplements.append(supp(ws(a.get_text()) or u.rsplit("/", 1)[-1], u, "PDF linked from the article",
                                                 bs_loc(a)))
        vis = BeautifulSoup(str(main), "lxml")
        for t in vis.select("script, style, noscript, template, .katex-mathml, annotation, mjx-container, .MathJax, svg"):
            t.decompose()
        self.doc.inventory["text_accounting"] = text_accounting(vis.get_text(" "), self.doc)
        if len(ws(main.get_text())) < 1500:
            self.doc.notes.append("very little static text: page probably needs a JavaScript render (Playwright)")
        return self.doc
