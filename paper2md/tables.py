"""Canonical table model and its Markdown rendering.

A table is kept as source cells: rows of {text, rowspan, colspan, header}. Rendering to a pipe
table keeps the Markdown math-capable; spanning structure is preserved by documented layout
transformations recorded per table:
  * header rows with spans → one row of complete column labels ("Group / Sub-label");
  * a body cell spanning rows → its value repeated in every row it covers;
  * a body cell spanning the full width (group rows) → value in the first column only;
  * a body cell spanning some columns → value repeated in each column it covers.
The grid itself stays in the record (doc.json), so nothing about the layout is lost.
"""
from __future__ import annotations

import re


def cell(text: str, rowspan=1, colspan=1, header=False) -> dict:
    return {"text": text, "rowspan": max(1, int(rowspan or 1)), "colspan": max(1, int(colspan or 1)),
            "header": bool(header)}


def span_of(el, kind: str) -> int:
    """rowspan/colspan from an attribute or a LaTeXML class (ltx_colspan_4)."""
    v = el.get(kind)
    if v:
        try:
            return int(v)
        except ValueError:
            return 1
    for c in el.get("class") or []:
        m = re.fullmatch(rf"ltx_{kind}_(\d+)", c)
        if m:
            return int(m.group(1))
    return 1


def expand(rows: list[list[dict]]) -> list[list[tuple]]:
    """Place cells on a rectangular matrix. Each slot: (text, origin (r, c), is_header, is_copy)."""
    occ: dict[tuple, tuple] = {}
    for r, row in enumerate(rows):
        c = 0
        for ce in row:
            while (r, c) in occ:
                c += 1
            for dr in range(ce["rowspan"]):
                for dc in range(ce["colspan"]):
                    occ[(r + dr, c + dc)] = (ce["text"], (r, c), ce["header"], bool(dr or dc))
            c += ce["colspan"]
    if not occ:
        return []
    nr = max(r for r, _ in occ) + 1
    nc = max(c for _, c in occ) + 1
    return [[occ.get((r, c), ("", None, False, False)) for c in range(nc)] for r in range(nr)]


def header_rows(rows: list[list[dict]]) -> int:
    """Rows marked as headers; if none are marked, leading rows with column spans (group labels)
    plus the sub-label row beneath them are inferred to be headers (0 when nothing is marked)."""
    n = 0
    for row in rows:
        if row and all(c["header"] for c in row):
            n += 1
        else:
            break
    return n


def inferred_header_rows(rows: list[list[dict]]) -> int:
    n = 0
    while n < len(rows) - 1 and any(c["colspan"] > 1 for c in rows[n]) and \
            not all(c["colspan"] == len(expand(rows)[0]) for c in rows[n]):
        n += 1
    return n + 1 if n else 0


def has_spans(rows) -> bool:
    return any(c["rowspan"] > 1 or c["colspan"] > 1 for row in rows for c in row)


def esc(t: str) -> str:
    """A bar inside math becomes \\vert; in prose it is escaped for the pipe table."""
    parts = re.split(r"((?<!\\)\$[^$]*(?<!\\)\$)", t.replace("\n", " "))
    return "".join(p.replace("|", r"\vert ") if i % 2 else re.sub(r"(?<!\\)\|", r"\\|", p)
                   for i, p in enumerate(parts)).strip()


def to_pipe(rows: list[list[dict]]) -> tuple[str, list[str]]:
    """Pipe-table Markdown and the list of layout transformations applied."""
    M = expand(rows)
    if not M:
        return "", []
    notes = []
    H = header_rows(rows)
    if not H:
        H = inferred_header_rows(rows) or 1
        if H > 1:
            notes.append(f"{H} header rows inferred (source marks none): leading rows with column spans")
    nc = len(M[0])
    if H > 1 or any(M[r][c][3] for r in range(H) for c in range(nc)):
        labels = []
        for c in range(nc):
            parts = []
            for r in range(H):
                t = M[r][c][0].strip()
                if t and (not parts or parts[-1] != t):
                    parts.append(t)
            labels.append(" / ".join(parts))
        notes.append(f"{H} header row(s) with spans combined into complete column labels")
    else:
        labels = [M[0][c][0] for c in range(nc)]
    body = []
    rep_rows = rep_cols = group_rows = 0
    for r in range(H, len(M)):
        row = []
        full = all(M[r][c][1] == M[r][0][1] for c in range(nc)) and nc > 1
        for c in range(nc):
            text, origin, _, copy = M[r][c]
            if copy and full:
                text = ""
            elif copy and origin[0] != r:
                rep_rows += 1
            elif copy:
                rep_cols += 1
            row.append(text)
        group_rows += full
        body.append(row)
    if rep_rows:
        notes.append(f"{rep_rows} cell value(s) repeated down their row span")
    if rep_cols:
        notes.append(f"{rep_cols} cell value(s) repeated across their column span")
    if group_rows:
        notes.append(f"{group_rows} full-width group row(s): label in the first column")
    md = ["| " + " | ".join(esc(x) for x in labels) + " |", "| " + " | ".join(["---"] * nc) + " |"]
    md += ["| " + " | ".join(esc(x) for x in row) + " |" for row in body]
    return "\n".join(md), notes


def validate(rows: list[list[dict]], md: str) -> list[str]:
    """Deterministic checks: rectangular after spans, every source cell placed, no stray pipes."""
    errs = []
    M = expand(rows)
    if not M:
        return ["empty table"]
    nc = len(M[0])
    if any(len(r) != nc for r in M):
        errs.append("not rectangular after spans")
    holes = sum(1 for r in M for s in r if s[1] is None)
    if holes:
        errs.append(f"{holes} empty slot(s) not covered by any source cell (ragged source rows)")
    placed = {s[1] for r in M for s in r if s[1] is not None}
    n_src = sum(len(r) for r in rows)
    if len(placed) != n_src:
        errs.append(f"{n_src - len(placed)} source cell(s) overlapped by spans")
    for line in md.split("\n"):
        body = re.sub(r"\\\|", "", line)
        if body.count("|") - 1 != nc:
            errs.append("row with wrong number of columns in Markdown")
            break
    return errs


def add_table(doc, rows: list[list[dict]], label: str = "", caption: str = "", note: str = "", **kw) -> dict:
    """Add a table block from source cells: pipe Markdown plus the grid, transformations recorded."""
    md, notes = to_pipe(rows)
    errs = validate(rows, md) if rows else ["no cells"]
    for n in notes:
        doc.change("table layout: " + n, "source grid (see block 'grid')", "pipe table", label=label)
    b = doc.add("table", md=md, grid=rows, label=label, caption=caption, note=note, **kw)
    if rows and errs:
        b["table_errors"] = errs
        doc.notes.append(f"{label or 'table'}: {'; '.join(errs)}")
    return b
