"""paper2md command line.

    paper2md INPUT [-s SUPPLEMENT ...] [-o OUT_DIR] [--key CITEKEY]
    paper2md setup      install the local models now (otherwise installed on first use)
    paper2md doctor     show what is installed and whether the API key is set

INPUT: a DOI, arXiv id, PMCID/PMID, URL (article page or PDF), or a local file (PDF, HTML, JATS XML,
DOCX, PPTX, ODT, RTF, EPUB, LaTeX, Markdown, image, ...). Supplements take the same kinds of input.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    warnings.filterwarnings("ignore")
    if argv[:1] == ["setup"]:
        from . import runtime
        runtime.ensure_all()
        print(json.dumps(runtime.status(), indent=1))
        return 0
    if argv[:1] == ["doctor"]:
        from . import runtime
        st = runtime.status()
        st["OPENROUTER_API_KEY"] = "set" if os.environ.get("OPENROUTER_API_KEY") else "MISSING"
        print(json.dumps(st, indent=1))
        return 0
    ap = argparse.ArgumentParser(prog="paper2md", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="DOI, arXiv id, PMCID, URL or file")
    ap.add_argument("-s", "--supplement", action="append", default=[], metavar="FILE_OR_URL",
                    help="supplementary file or URL (repeatable; any supported format)")
    ap.add_argument("-o", "--out", default=".", help="output folder (the note, attachments/, .paper2md/ records)")
    ap.add_argument("--key", help="citekey and file name (default: first-author surname + year)")
    ap.add_argument("--no-resolve", action="store_true", help="keep references as printed (no lookup)")
    ap.add_argument("--no-auto-supplements", action="store_true",
                    help="do not download supplements discovered at the source")
    a = ap.parse_args(argv)
    if not os.environ.get("OPENROUTER_API_KEY"):
        print("paper2md: set OPENROUTER_API_KEY (https://openrouter.ai/keys)", file=sys.stderr)
        return 2
    from .pipeline import convert
    rep = convert(a.input, a.out, supplements_in=a.supplement, key=a.key, resolve=not a.no_resolve,
                  auto_supplements=not a.no_auto_supplements)
    c = rep["checks"]
    print(json.dumps({"note": rep["note"], "route": rep["route"], "seconds": rep["seconds"],
                      "llm_cost_usd": rep["llm_cost_usd"],
                      "katex_failures": c["math"]["katex_failures"],
                      "references": c["citations"]["refs_total"],
                      "dangling_links": len(c["citations"]["dangling_links"]) + len(c["dangling_block_links"]),
                      "rerender_identical": rep["record"]["rerender_identical"],
                      "notes": rep["notes"][:10]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
