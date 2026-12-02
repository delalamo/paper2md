#!/usr/bin/env python3
"""Offline fixture tests for the conversion pipeline (no network, no LLM).

    .venv/bin/python tests/test_pipeline.py

Each validator is paired with an intentionally broken case that it must reject.
"""
from __future__ import annotations

import collections
import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paper2md import record  # noqa: E402
from paper2md.model import Doc, Ref  # noqa: E402
from paper2md.render import Renderer  # noqa: E402
from paper2md.routes.pdf_vlm import PdfVlmConverter  # noqa: E402

TESTS = []


def test(f):
    TESTS.append(f)
    return f


def pdf_conv(words=(), hyph=()):
    c = PdfVlmConverter("/dev/null", Path(tempfile.mkdtemp()), "k")
    c.doc, c.sha = Doc("pdf_vlm", {}, {"title": "T"}), "0" * 64
    c.words, c.hyph_words, c.line_breaks = collections.Counter(words), collections.Counter(hyph), []
    return c


# ------------------------------------------------------------------ Phase 1: durable record
@test
def record_roundtrip_and_locator_check():
    d = Doc("t", {"url": "u"}, {"title": "T"})
    d.refs["a"] = Ref("a", "A. Author. Title. 2020.", loc={"kind": "xml", "xpath": "/r"})
    d.cur_loc = {"kind": "xml", "xpath": "/p[1]"}
    d.add("para", text="see ⟦c:a⟧")
    d.change("rule", "x", "y")
    p = Path(tempfile.mkdtemp()) / "doc.json"
    md = Renderer(d, "k").render()
    record.save(d, p, {"key": "k"})
    md2, _ = record.render_from(p)
    assert md == md2, "offline re-render differs"
    assert record.record_checks(d)["blocks_without_locator"] == 0
    d.cur_loc = None
    d.add("para", text="no locator")                       # broken: block without locator
    assert record.record_checks(d)["blocks_without_locator"] == 1, "missing locator not detected"


# ------------------------------------------------------------------ Phase 2: citations
@test
def footnote_citations_numbered_at_call_site():
    d = Doc("t", {}, {"title": "T"})
    for k in "abc":
        d.refs[k] = Ref(k, k)
    d.footnotes["1"] = "see ⟦c:b⟧"
    d.add("para", text="x[^1] then ⟦c:c⟧ and ⟦c:a⟧", loc={"k": 1})
    r = Renderer(d, "k")
    r.render()
    assert r.num == {"b": 1, "c": 2, "a": 3}, r.num


@test
def author_year_citations_linked_and_unresolved_recorded():
    c = pdf_conv()
    c.doc.refs = {"a1": Ref("a1", "Smith, J., Jones, K. Deep things. Nature 1, 2 (2020)."),
                  "a2": Ref("a2", "Brown, A. et al. Other things. Science (2019a)."),
                  "a3": Ref("a3", "Brown, A. More things. Cell (2019b).")}
    c.doc.add("para", text="As shown (Smith and Jones, 2020; Brown et al., 2019a), and Brown (2019b) "
                           "agrees, unlike (Nobody, 2018) or (n = 2019).", loc={"k": 1})
    c.author_year_citations()
    t = c.doc.blocks[0]["text"]
    assert "⟦c:a1|a2⟧" in t and "Brown⟦c:a3⟧" in t, t
    assert "(Nobody, 2018)" in t and "(n = 2019)" in t, t
    st = collections.Counter(o["status"] for o in c.doc.cite_occurrences)
    assert st == {"linked": 2, "unresolved": 1}, st


# ------------------------------------------------------------------ Phase 2: PDF page tracking and hyphens
@test
def hyphen_decisions_follow_text_layer():
    c = pdf_conv(words={"transformation": 2, "alphafold": 3}, hyph={"self-supervised": 2})
    assert c.hyphen_decision("trans", "formation")[0] is True
    assert c.hyphen_decision("self", "supervised")[0] is False      # broken case for a naive joiner
    assert c.hyphen_decision("Alpha", "Fold")[0] is True              # camel-case name, evidence wins
    j, ev = c.hyphen_decision("light", "opening")
    assert j is True and "unverified" in ev


@test
def paragraph_spanning_pages_records_both():
    c = pdf_conv(hyph={"self-supervised": 1})
    text = c.parse_pages(["## Intro\n\nWe train a self-", "<<CONT>>supervised model.\n\nNext para."])
    c.to_blocks(text)
    paras = [b for b in c.doc.blocks if b["type"] == "para"]
    assert paras[0]["text"] == "We train a self-supervised model.", paras[0]["text"]
    assert paras[0]["loc"]["pages"] == [1, 2], paras[0]["loc"]
    assert paras[1]["loc"]["pages"] == [2], paras[1]["loc"]
    assert any(ch["rule"].startswith("page-break hyphen kept") for ch in c.doc.changes)



@test
def empty_continuation_does_not_swallow_next_block():
    c = pdf_conv()
    c.to_blocks(c.parse_pages(["Last paragraph of page one.", "<<CONT>>\n\n**Table 1:** Results.\n\n| a | b |\n|---|---|\n| 1 | 2 |"]))
    assert [b["type"] for b in c.doc.blocks] == ["para", "para", "table"], [b["type"] for b in c.doc.blocks]
    assert c.doc.blocks[0]["text"] == "Last paragraph of page one."


# ------------------------------------------------------------------ Phase 5: tables
@test
def spanning_tables_keep_their_structure():
    from paper2md.tables import cell, to_pipe, validate
    rows = [[cell("", rowspan=2), cell("VE", colspan=2)], [cell("FID"), cell("NLL")],
            [cell("A", rowspan=2), cell("1"), cell("2")], [cell("3"), cell("4")]]
    md, notes = to_pipe(rows)
    assert md.split("\n")[0] == "|  | VE / FID | VE / NLL |", md
    assert md.split("\n")[3] == "| A | 3 | 4 |", md                 # row-span value repeated
    assert any("inferred" in n for n in notes) and not validate(rows, md)
    broken = [[cell("a"), cell("b", colspan=3)], [cell("1"), cell("2")]]   # ragged: holes after spans
    assert validate(broken, to_pipe(broken)[0]), "ragged table accepted"



# ------------------------------------------------------------------ Phase 6: supplements
@test
def supplement_is_namespaced_and_anchors_do_not_collide():
    import re as _re
    from paper2md.supplements import append_supplement, ingest
    main = Doc("jats", {}, {"title": "T"})
    main.refs["r1"] = Ref("r1", "Main ref 2020")
    main.add("math", tex="a=b", tag="1", loc={"k": 1})
    main.add("para", text="see ⟦c:r1⟧", loc={"k": 2})
    si = Doc("pdf_vlm", {}, {})
    si.refs["r1"] = Ref("r1", "SI ref 2019")
    si.footnotes["1"] = "note ⟦c:r1⟧"
    si.add("math", tex="c=d", tag="1", loc={"k": 3})
    si.add("para", text="SI text[^1] ⟦c:r1⟧", loc={"k": 4})
    append_supplement(main, si, {"ns": "supp1", "label": "Supplementary Information", "caption": ""})
    assert set(main.refs) == {"r1", "supp1:r1"} and "supp1:r1" in main.blocks[-1]["text"]
    md = Renderer(main, "k").render()
    anchors = _re.findall(r"(?:^|\s)\^(k-[\w.-]+)$", md, _re.M)
    assert len(anchors) == len(set(anchors)), [a for a in anchors if anchors.count(a) > 1]
    assert "^k-supp1-equation-001" in md and "^k-equation-001" in md
    # every discovered supplement gets a disposition, even one missing from the package
    supps = [{"label": "Data 1", "caption": "", "url": "", "href": "x.xlsx", "loc": None, "disposition": None}]
    ingest(main, supps, Path(tempfile.mkdtemp()), "k")
    assert supps[0]["disposition"] == "unavailable"



# ------------------------------------------------------------------ Phase 7: dynamic HTML
@test
def dynamic_figures_become_snapshot_targets_and_icons_furniture():
    doc, _ = blog_walk("""<p>Text.</p>
      <figure><div id="chart"></div><script>draw('#chart')</script><figcaption>Interactive chart.</figcaption></figure>
      <p>See <a href="#x"><svg width="12" height="12"><path d="M0"/></svg></a> here.</p>
      <svg width="12" height="12"><path d="M0"/></svg>
      <canvas id="c1" width="400" height="300"></canvas>""")
    figs = [b for b in doc.blocks if b["type"] == "figure"]
    assert [f["dynamic"]["css"] for f in figs] == ["[id='chart']", "[id='c1']"], [f.get("dynamic") for f in figs]
    assert figs[0]["caption"] == "Interactive chart."
    assert any(e["reason"] == "decorative icon" for e in doc.excluded)


# ------------------------------------------------------------------ Phase 8: equation OCR protocol
@test
def equation_protocol_agree_escalate_and_flag():
    from paper2md import equations as E
    fake = {"pp-m": {"a": "x^{2}", "b": "\\alpha+1", "c": "y=1"},
            "pix2tex": {"a": "x^2", "b": "\\alpha+l", "c": "y=7"},
            "pp-l": {"b": "\\alpha+l", "c": "y=4"}}
    orig_ocr, orig_parse = E.ocr, E.parses
    E.ocr = lambda m, crops: {k: {"latex": fake[m][k]} for k in crops}
    E.parses = lambda texs: [True] * len(texs)
    try:
        r = E.protocol({"a": b"1", "b": b"2", "c": b"3"})
    finally:
        E.ocr, E.parses = orig_ocr, orig_parse
    assert r["a"]["status"].startswith("agree") and r["a"]["tex"] == "x^{2}" and not r["a"]["needs_final_check"]
    assert r["b"]["status"] == "escalated: L agrees with pix2tex" and r["b"]["tex"] == "\\alpha+l"
    assert r["c"]["needs_final_check"] and r["c"]["tex"] is None and set(r["c"]["candidates"]) == {
        "PP-FormulaNet_plus-M", "pix2tex", "PP-FormulaNet_plus-L"}, r["c"]
    assert E.strip_eqno("a=b \\qquad (12)") == "a=b" and E.strip_eqno("a=b\\tag{3}") == "a=b"



# ------------------------------------------------------------------ Phase 9: figure placement
@test
def caption_on_facing_page_and_captionless_artwork():
    import fitz
    from paper2md.figures import Region, place_orphans
    pdf = fitz.open()
    for _ in range(3):
        pg = pdf.new_page(width=600, height=800)
    p1, p3 = pdf.load_page(0), pdf.load_page(2)
    p1.draw_rect(fitz.Rect(60, 80, 540, 700), color=(0, 0, 0), fill=(0.3, 0.5, 0.8))   # full-page artwork
    p3.draw_rect(fitz.Rect(60, 400, 540, 600), color=(0, 0, 0), fill=(0.8, 0.2, 0.2))  # artwork, no caption
    layout = {"pages": {str(i): [600, 800] for i in (1, 2, 3)},
              "pictures": [{"boxes": [{"page": 1, "l": 60, "t": 80, "r": 540, "b": 700}]},
                           {"boxes": [{"page": 3, "l": 60, "t": 400, "r": 540, "b": 600}]}]}
    cap = Region("figure 1", "Figure 1", 2, [], [60, 100, 540, 160], "Figure 1. Caption text.", 0, "docling",
                 ["caption found but no artwork region"])
    regs = place_orphans(pdf, layout, [cap], {}, {}, "docling")
    f1 = next(r for r in regs if r.label == "figure 1")
    assert f1.page == 1 and f1.caption_page == 2 and f1.rect and any("caption printed on page 2" in f for f in f1.flags)
    un = [r for r in regs if r.label.startswith("unlabelled")]
    assert len(un) == 1 and un[0].page == 3 and un[0].caption_text == "" and un[0].flags, un


# ------------------------------------------------------------------ Phase 3: completeness
@test
def completeness_rejects_abstract_only_and_names_patchable_objects():
    from paper2md.checks import completeness
    d = Doc("jats", {}, {"title": "T"})
    d.add("para", text="Short abstract only.", loc={"k": 1})
    assert not completeness(d)["ok"], "abstract-only source accepted"          # broken source
    d.add("para", text="word " * 1500, loc={"k": 2})
    d.add("figure", images=[], label="Figure 2", caption="c", loc={"k": 3})
    c = completeness(d)
    assert c["ok"] and [p["label"] for p in c["problems"] if p["severity"] == "patchable"] == ["Figure 2"]


# ------------------------------------------------------------------ Phase 4: content-aware traversal
def blog_walk(html: str):
    from bs4 import BeautifulSoup
    from paper2md.routes.blog import BlogConverter
    from paper2md.traverse import text_accounting
    b = BlogConverter("https://example.org/post", Path(tempfile.mkdtemp()), "k")
    b.doc, b.dollar_dollar_inline, b.stop_at = Doc("blog_html", {}, {"title": "T"}), False, None
    main = BeautifulSoup(html, "lxml").body
    b.walk(main, 2)
    return b.doc, text_accounting(main.get_text(" "), b.doc)


@test
def appendix_and_asides_are_converted_or_recorded():
    doc, acc = blog_walk("""<h2>Intro</h2><p>Body text here.</p>
      <aside>A margin note that explains the derivation of the loss in more detail for readers.</aside>
      <aside>Share</aside><nav>Home About</nav>
      <d-appendix><h3>Derivation of Eq. 3</h3><p>The proof follows from Bayes rule.</p>
        <h3>Acknowledgments</h3><p>We thank our colleagues.</p></d-appendix>""")
    text = " ".join(b.get("text", "") for b in doc.blocks)
    assert "margin note" in text and "proof follows" in text, text
    assert {(e["class"], e["text"][:5]) for e in doc.excluded} >= {("furniture", "Share"), ("duplicate", "Home "),
                                                                    ("administrative", "Ackno")}
    assert acc["recall"] == 1.0, acc


@test
def accounting_flags_scientific_text_dropped_as_furniture():
    from paper2md.traverse import text_accounting
    d = Doc("blog_html", {}, {"title": "T"})
    d.exclude("as shown in Figure 3 the loss $L$ decreases", {"k": 1}, "furniture", "<aside>: short aside")
    assert text_accounting("as shown in Figure 3 the loss decreases", d)["scientific_text_in_excluded"]


# ------------------------------------------------------------------ note template (hnin2022 layout)
@test
def note_template_anchors_crossrefs_footnotes_and_references():
    import re as _re
    d = Doc("arxiv_html", {"url": "https://arxiv.org/abs/1"}, {"title": "T", "authors": ["A B"], "date": "2020-01-02"})
    d.refs["r1"] = Ref("r1", "Ref one 2019")
    d.footnotes["f1"] = "A footnote ⟦c:r1⟧."
    d.add("heading", level=2, text="Abstract")
    d.add("para", text="Abstract text.")
    d.add("heading", level=2, text="Introduction", number="1")
    d.add("para", text="See Figure 1, Table 2, Section 2.1 and Eq. (3).[^f1]")
    d.add("heading", level=3, text="2.1 Notation")
    d.add("heading", level=5, text="Run-in title")
    d.add("math", tex="x=1", tag="3")
    d.add("math", tex="y=2", tag="")
    d.add("figure", images=["a.png"], label="Figure 1", caption="Cap.")
    d.add("table", md="| a | b |\n| --- | --- |\n| 1 | 2 |", label="Table 2", caption="Tab cap.")
    md = Renderer(d, "k").render()
    for anchor in ("^k-title", "^k-abstract-heading", "^k-abstract", "^k-s1-heading", "^k-p-002", "^k-s2-1-heading",
                   "^k-run-in-heading-001", "^k-equation-003", "^k-equation-u001", "^k-fig1-artwork", "^k-fig1",
                   "^k-table2", "^k-footnote-1"):
        assert _re.search(r"(?m)^" + _re.escape(anchor) + r"$", md), anchor
    assert "## 1 Introduction" in md and "<strong>Run-in title</strong>" in md
    assert "Figure [[#^k-fig1-artwork|1]]" in md and "Table [[#^k-table2|2]]" in md
    assert "Section [[#^k-s2-1-heading|2.1]]" in md and "Eq. ([[#^k-equation-003|3]])" in md
    assert "<sup>1</sup>" in md and "<strong>Footnote 1. </strong>A footnote" in md
    assert md.index("**Table 2.** Tab cap.") > md.index("| 1 | 2 |")        # caption below the table
    assert "**[[#^k-fig1-artwork|Figure 1]].** Cap." in md
    assert "Source notes" not in md and "[^" not in md
    links = set(_re.findall(r"\[\[#\^([^|\]]+)", md))
    anchors = set(_re.findall(r"(?m)\^([\w.-]+)\s*$", md))
    assert links <= anchors, links - anchors


@test
def title_similarity_is_on_a_0_to_100_scale_and_rejects_subsets():
    from paper2md.resolve import tsim
    assert tsim("Denoising Diffusion Probabilistic Models", "Denoising diffusion probabilistic models") >= 95
    assert tsim("Red Squirrels Swimming a Lake", "Swimming in the lake") < 92


@test
def local_files_route_by_content():
    from paper2md.router import file_cands
    tmp = Path(tempfile.mkdtemp())
    (tmp / "a.bin").write_bytes(b"%PDF-1.7 ...")
    (tmp / "b.nxml").write_text('<?xml version="1.0"?><article><front/></article>')
    (tmp / "c.htm").write_text("<!doctype html><html><body>x</body></html>")
    (tmp / "d.docx").write_bytes(b"PK..")
    (tmp / "e.png").write_bytes(b"\x89PNG....")
    got = [file_cands(str(tmp / n))[0]["route"] for n in ("a.bin", "b.nxml", "c.htm", "d.docx")]
    assert got == ["pdf_vlm", "jats", "blog_html", "document"], got
    assert file_cands(str(tmp / "e.png"))[0]["args"].get("image")


if __name__ == "__main__":
    bad = 0
    for t in TESTS:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception:
            bad += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"{len(TESTS) - bad}/{len(TESTS)} passed")
    sys.exit(1 if bad else 0)
