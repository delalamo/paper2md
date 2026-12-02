"""HTML → inline Markdown with pluggable hooks for math and citations."""
from __future__ import annotations

import re
from typing import Callable, Optional

from bs4 import NavigableString, Tag, Comment

Hook = Callable[[Tag], Optional[str]]   # return Markdown for the node, or None to fall through


def escape_text(s: str) -> str:
    # Literal dollars in prose must not open math; asterisks/underscores must not become emphasis.
    s = s.replace("\\", "\\\\").replace("$", r"\$").replace("*", r"\*")
    s = re.sub(r"(?<=\s)_|^_|_(?=\s)|_$", r"\\_", s)
    s = s.replace("[[", r"\[\[")
    return s


def wrap(mark: str, inner: str) -> str:
    if not inner.strip():
        return inner
    lead = inner[: len(inner) - len(inner.lstrip())]
    trail = inner[len(inner.rstrip()):]
    return f"{lead}{mark}{inner.strip()}{mark}{trail}"


def to_md(node, hooks: list[Hook], raw_text_math: bool = False) -> str:
    out: list[str] = []
    for ch in node.children if isinstance(node, Tag) else [node]:
        if isinstance(ch, Comment):
            continue
        if isinstance(ch, NavigableString):
            t = re.sub(r"\s+", " ", str(ch))
            out.append(t if raw_text_math else escape_text(t))
            continue
        if not isinstance(ch, Tag):
            continue
        done = None
        for h in hooks:
            done = h(ch)
            if done is not None:
                break
        if done is not None:
            out.append(done)
            continue
        name = ch.name
        cls = " ".join(ch.get("class") or [])
        if name in ("script", "style", "noscript", "button", "svg", "nav"):
            continue
        inner = to_md(ch, hooks, raw_text_math)
        if name in ("em", "i") or "ltx_font_italic" in cls:
            out.append(wrap("*", inner))
        elif name in ("strong", "b") or "ltx_font_bold" in cls:
            out.append(wrap("**", inner))
        elif name == "sup":
            out.append(f"<sup>{inner.strip()}</sup>")
        elif name == "sub":
            out.append(f"<sub>{inner.strip()}</sub>")
        elif name == "code":
            out.append("`" + ch.get_text() + "`")
        elif name == "br":
            out.append(" ")
        elif name == "a" and ch.get("href", "").startswith("http") and inner.strip():
            out.append(f"[{inner.strip()}]({ch['href']})")
        else:
            out.append(inner)
    s = "".join(out)
    return re.sub(r"[ \t]+", " ", s)


def tidy(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([,.;:)\]])", r"\1", s)     # no space before punctuation
    s = re.sub(r"([(\[])\s+", r"\1", s)
    s = re.sub(r"\s+(⟦c:)", r"\1", s)           # citation group hugs preceding word
    return s
