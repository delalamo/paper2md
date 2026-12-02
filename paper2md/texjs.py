"""KaTeX parsing and MathML → LaTeX, in an embedded V8 engine (mini-racer): no Node.js needed.

Vendored, unmodified upstream builds: js/katex.min.js (KaTeX 0.19.1, MIT) and
js/mathml-to-latex.min.js (mathml-to-latex 1.8.0 UMD bundle, MIT).
"""
from __future__ import annotations

import json
import threading

from .util import PKG

_ctx = None
_lock = threading.Lock()


def _engine():
    global _ctx
    if _ctx is None:
        from py_mini_racer import MiniRacer
        c = MiniRacer()
        c.eval((PKG / "js/katex.min.js").read_text(encoding="utf-8"))
        c.eval((PKG / "js/mathml-to-latex.min.js").read_text(encoding="utf-8"))
        c.eval("""
var __katexCheck = function (items) {
  return JSON.stringify(items.map(function (it) {
    try {
      katex.renderToString(it.tex, {displayMode: !!it.display, throwOnError: true, strict: "ignore", trust: false});
      return {ok: true};
    } catch (e) { return {ok: false, error: String(e.message || e).slice(0, 300)}; }
  }));
};
var __mathml = function (items) {
  return JSON.stringify(items.map(function (m) {
    try { return MathMLToLaTeX.MathMLToLaTeX.convert(m); } catch (e) { return null; }
  }));
};""")
        _ctx = c
    return _ctx


def _call(fn: str, items: list, chunk: int = 500) -> list:
    out = []
    with _lock:
        c = _engine()
        for i in range(0, len(items), chunk):
            out += json.loads(c.eval(f"{fn}({json.dumps(items[i:i + chunk])})"))
    return out


def katex_check(items: list[dict]) -> list[dict]:
    return _call("__katexCheck", items) if items else []


def mathml_to_latex(items: list[str]) -> list[str | None]:
    return _call("__mathml", items) if items else []
