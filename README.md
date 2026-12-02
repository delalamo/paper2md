# paper2md

One-shot conversion of a scientific paper into a single, structured Markdown note for Obsidian, with
its figures, equations, tables, linked citations and supplements.

```bash
paper2md 10.1038/s41467-023-38063-x                 # a DOI
paper2md 2006.11239                                 # an arXiv id (or arxiv.org URL)
paper2md PMC10129313                                # a PMCID or PMID
paper2md https://distill.pub/2021/gnn-intro/        # a web article
paper2md paper.pdf -s supplement.pdf -s data.xlsx   # any file, with any supplements
```

The input can be a DOI, arXiv id, PMCID/PMID, a URL (article page or PDF), or a local file: PDF, HTML,
JATS XML, DOCX, PPTX, ODT, RTF, EPUB, LaTeX, Markdown, plain text or an image. Supplements (`-s`,
repeatable) take the same kinds of input; data files (spreadsheets, archives, structures, videos) are
attached and listed rather than converted.

**Requirements:** Python 3.10–3.12 and an [OpenRouter API key](https://openrouter.ai/keys). Everything
else (layout and equation models, a headless browser) is downloaded on first use and runs locally.

## Install

```bash
pip install .            # from this folder
export OPENROUTER_API_KEY=sk-or-...
paper2md setup           # optional: download the local models now (~4.5 GB) instead of on first use
paper2md doctor          # shows what is installed and whether the key is set
```

`paper2md setup` creates one isolated Python environment for the local models under
`~/.cache/paper2md/models` (override with `PAPER2MD_HOME`), downloads each model weight from a pinned
revision and checks its SHA-256, and installs Playwright's headless Chromium. Nothing is installed
into your own Python environment beyond the small dependencies in `pyproject.toml`.

## Output

```
OUT/
  ho2020.md                       the note
  attachments/ho2020-fig-1.png    figures, snapshots, linked data files
  .paper2md/ho2020/               the record (hidden from Obsidian)
    doc.json                      canonical document; re-renders the note offline, byte for byte
    changes.json                  every transformation, exclusion and render-time rewrite, with locators
    report.json                   routing, checks, notes, costs
```

The citekey (and file name) is the first author's surname plus the year (`ho2020`); `--key` overrides
it, and a different paper already in `OUT` under the same key gets a `b`, `c`, … suffix.

The note follows the `paper-margin` template:

```markdown
---
citekey: ho2020
title: Denoising Diffusion Probabilistic Models
authors:
- Jonathan Ho
publication_date: '2020-12-16'
venue: arXiv
doi: 10.48550/arXiv.2006.11239
version_in_kb: arXiv 2006.11239v2, 16 December 2020
source_url: https://arxiv.org/abs/2006.11239v2
cssclasses:
- paper-margin
---

# Denoising Diffusion Probabilistic Models

^ho2020-title

## 1 Introduction

^ho2020-s1-heading

> [!cite|margin llm]- References (1)
> - [[#^ho2020-ref-r001|1]] Goodfellow, I. *et al.* Generative adversarial nets. … [doi:…](https://doi.org/…)

Deep generative models … <sup class="citation-group">&#91;[[#^ho2020-ref-r001|1]]&#93;</sup>, as in
Figure [[#^ho2020-fig1-artwork|1]] and Eq. [[#^ho2020-equation-005|5]].

^ho2020-p-002

$$
L = \mathbb{E}_q\left[ … \right] \tag{5}
$$

^ho2020-equation-005

![[ho2020-fig-1.png]]
^ho2020-fig1-artwork

**[[#^ho2020-fig1-artwork|Figure 1]].** Generated samples on CelebA-HQ …

^ho2020-fig1

## References

1. Goodfellow, I. *et al.* Generative adversarial nets. *Advances in Neural Information Processing Systems* **27** (2014). [Source](https://…) ^ho2020-ref-r001
```

| Element | Markdown | Anchor |
|---|---|---|
| Title | `# Title` | `^key-title` |
| Headings | printed numbers kept, `## 2.1 Notation` | `^key-s2-1-heading`, `^key-sA-heading`, `^key-abstract-heading` |
| Run-in headings | `<strong>Title</strong>` | `^key-run-in-heading-001` |
| Paragraphs, lists | one block each | `^key-p-002`, `^key-list-001`, abstract `^key-abstract` |
| Equations | `$$ … \tag{n} $$`, inline `$…$` | `^key-equation-005`, untagged `^key-equation-u001` |
| Figures | `![[file]]`, then a bold linked label and the caption | `^key-fig1-artwork`, `^key-fig1` (`sfig`, `edfig` for supplementary / extended data) |
| Tables | pipe table, then `**Table 1.** caption` | `^key-table1` |
| Footnotes | `<sup>1</sup>` at the call site; `<strong>Footnote 1. </strong>…` after the block | `^key-footnote-1` |
| Citations | `<sup class="citation-group">`, numbered by first appearance; collapsed margin callout per block | `^key-ref-r001` |
| Cross-references | "Figure 1", "Table 2", "Section 3.1", "Eq. (4)", "Appendix A" link to their anchors | |
| Supplements | `## Supplementary information: …`, own namespace | `^key-supp1-…` |

Nothing is invented: a figure with no printed caption stays unlabelled; a reference that cannot be
verified keeps its printed text; an equation the models disagree on is flagged, not guessed.

## How it works

1. **Plan sources.** The identifier is classified and the best available edition is chosen. Structured
   sources come first because they carry the author's TeX and original figure files: arXiv LaTeXML HTML
   (pinned version), then PMC open-access JATS (pinned PMC version), then Europe PMC preprint JATS, then
   the same edition's PDF. A DOI without open full text falls back to a registered preprint (Crossref
   `has-preprint`) and then to open-access PDFs listed by OpenAlex. A local file is routed by content.
2. **Convert.** One converter per source type turns it into the same document model (blocks, references,
   footnotes, assets), recording a locator, every change and every excluded element:
   - *arXiv HTML / JATS:* text, TeX (MathML converted when there is no TeX), figures, tables with spans,
     footnotes, appendices, and supplements discovered in the package.
   - *Web articles:* the static HTML; interactive figures (SVG, canvas, iframes, custom elements) become
     static screenshots in headless Chromium, with the live URL recorded.
   - *PDF:* each page image is transcribed by a vision model with the text layer as a spelling hint.
     Hyphenation is decided from text-layer evidence; bibliographies are parsed, numeric and author–year
     citations linked. Figures are cropped at 300 dpi from regions found by a local layout model
     (Docling) and checked against a second, geometric strategy. Tables are re-transcribed as cell grids
     and checked cell by cell. Display equations go through the **equation protocol** below.
   - *Other documents:* the file's own structure is read locally (Docling's DOCX/PPTX/… readers, with
     Word equations as LaTeX), then parsed exactly like a PDF transcription.
3. **Check and patch.** A completeness check compares the result with the source inventory (sections,
   figures, tables, equations, references, body length). A fatal gap moves on to the next source; a
   patchable one is filled from the matching PDF, such as figure artwork that is SVG in the HTML or a
   table that exists only as an image.
4. **Supplements.** Every discovered or supplied supplement gets one recorded disposition: converted
   (appended under its own heading and namespace), linked data, administrative (peer-review files,
   reporting summaries), too large, unavailable or unsupported.
5. **Metadata.** The frontmatter comes from the source; for files, the arXiv id or DOI printed in the
   document is looked up, then a title search runs (Crossref, then OpenAlex). A looked-up record is used
   only if its title matches the document's own title.
6. **References.** Each entry is parsed and resolved against Crossref, arXiv, Semantic Scholar and
   OpenAlex. A preprint later published is upgraded with the relation recorded. Each resolved entry is
   formatted in one house style; unresolved entries keep their printed text.
7. **Render and verify.** The note is rendered and validated: KaTeX parses every expression, every
   citation and cross-reference link has an anchor, and the record re-renders the identical note.

### Equation protocol (PDF display equations)

Equations that exist only as images are read by two local models from a 300 dpi crop, with the printed
equation number cut off:

1. **PP-FormulaNet_plus-M** and **pix2tex** both read the crop. If they agree after normalisation and
   both parse, the reading is accepted.
2. Otherwise **PP-FormulaNet_plus-L** reads it. If L agrees with one of them, that reading is accepted.
3. If L proposes a third reading, nothing is accepted. The page transcription is kept, all candidates
   are stored, and the equation is flagged `needs_final_check`.

Equations without a crop, and flagged ones, are compared with the page image by the vision model; a
mismatch is escalated to the stronger model.

### Models

| Where | Model | Runs |
|---|---|---|
| PDF page transcription, equation check, figure-crop check, table transcription, reference parsing | `anthropic/claude-haiku-5.5` | OpenRouter |
| Equation escalation, table cell check | `anthropic/claude-sonnet-5.5` | OpenRouter |
| Layout (figure, caption and formula regions), DOCX/PPTX/… readers | Docling 2.150.1 (`docling-layout-heron`) | local |
| Equation OCR | PP-FormulaNet_plus-M and -L (PaddleOCR 3.4), pix2tex 0.1.4 | local, CPU |
| Math validation, MathML → LaTeX | KaTeX 0.19.1, mathml-to-latex 1.8.0 (embedded V8) | local |
| Dynamic web figures | Chromium via Playwright | local |

`PAPER2MD_MODEL` replaces every OpenRouter model at once; `PAPER2MD_CHEAP` and `PAPER2MD_STRONG` replace
one tier. Structured sources (arXiv HTML, JATS, web articles) use the API only for reference parsing.

### Measured runs

| Input | Route | Time | API cost |
|---|---|---|---|
| `10.48550/arXiv.2006.11239` (DDPM) | arXiv HTML; 2 SVG figures cropped from the PDF | 3 min | $0.001 |
| `10.1038/s41467-023-38063-x` (IgFold), with its supplement PDF | PMC JATS + PDF supplement | 2 min | $0.013 |
| DDPM as a local 25-page PDF | PDF | 10 min (first run, models loading) | $0.19 |
| `https://distill.pub/2021/gnn-intro/` | web article, interactive figures screenshotted | 2 min | $0.001 |
| A DOCX with a DOCX supplement | document | 5 s | $0 |

Most of the time on structured sources is spent in polite, rate-limited reference lookups. Everything
is cached under `PAPER2MD_HOME`, so a repeat conversion is fast and free.

## Configuration

| Variable | Purpose |
|---|---|
| `OPENROUTER_API_KEY` | required |
| `PAPER2MD_HOME` | cache, model environment and weights (default `~/.cache/paper2md`) |
| `PAPER2MD_MODEL`, `PAPER2MD_CHEAP`, `PAPER2MD_STRONG` | OpenRouter model ids |
| `OPENALEX_API_KEY`, `S2_API_KEY` | optional free keys; raise the OpenAlex / Semantic Scholar rate limits for large batches |
| `PAPER2MD_MODELS_PYTHON` | use an existing interpreter that already has Docling 2.150.1 instead of creating one |

Options: `--key`, `-o/--out`, `-s/--supplement`, `--no-resolve` (keep references as printed),
`--no-auto-supplements` (do not download supplements found at the source).

## Limits

- Publisher landing pages and paywalled PDFs are not fetched. Supply the PDF when a DOI has no open
  full text.
- bioRxiv/medRxiv HTML is not scraped; their preprints are reached through Europe PMC when it holds the
  full text.
- Without `OPENALEX_API_KEY`, OpenAlex allows a limited number of keyless requests per day; once it is
  exhausted, more references stay unresolved (printed text kept) until the quota resets.
- The arXiv export API sometimes refuses clients (HTTP 403); metadata then comes from the abstract pages.
- Flagged items (equations, table grids, figure crops) are listed in `report.json` under `notes` for a
  final human check.

## Development

```bash
python tests/test_pipeline.py    # offline fixture tests: no network, no API calls
```

On macOS, a virtual environment inside a folder synced by iCloud can have its `.pth` files flagged
hidden, which Python 3.12 skips, so an editable install (`pip install -e .`) stops importing. Use
`pip install .` or keep the environment outside synced folders.

## Third-party components

Vendored in `paper2md/js/`: KaTeX (MIT) and mathml-to-latex (MIT), unmodified upstream builds with their
licence files. Downloaded at setup, under their own licences: Docling and its layout model, PaddleOCR
and the PP-FormulaNet_plus weights, pix2tex and its weights, and Playwright's Chromium.

## Licence

paper2md is released under the [MIT License](LICENSE). The third-party components above keep their
own licences.
