"""Tables that exist only as images (JATS table graphics, PDF pages): cell-grid transcription by a
cheap vision model, then an independent cell-by-cell check by a stronger one.

Accepted only when the checker finds every cell correct; otherwise the checker's corrected grid
is kept and the table is flagged for the final check. Both outputs stay in the record.
"""
from __future__ import annotations

import json

from . import llm
from .tables import cell

GRID_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["found", "rows"],
    "properties": {
        "found": {"type": "boolean"},
        "rows": {"type": "array", "items": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["text", "rowspan", "colspan", "header"],
            "properties": {"text": {"type": "string"}, "rowspan": {"type": "integer"},
                           "colspan": {"type": "integer"}, "header": {"type": "boolean"}}}}}}}

CHECK_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["verdict", "issues", "rows"],
    "properties": {
        "verdict": {"type": "string", "enum": ["match", "mismatch"]},
        "issues": {"type": "array", "items": {"type": "string"}},
        "rows": GRID_SCHEMA["properties"]["rows"]}}

RULES = """Rules for the grid:
- One entry per source cell, row by row, left to right. A cell spanning several columns/rows appears ONCE with colspan/rowspan > 1; the cells it covers are not repeated.
- header = true for column-header cells (including multi-level headers).
- Text exactly as printed: keep numbers, signs, ±, units, footnote markers, bold as **x**, italic as *x*. Mathematics as LaTeX in $...$.
- Empty cells are "" (keep them so every row covers the full width)."""


def transcribe_table(image: bytes, what: str, hint: str = "", model: str = llm.CHEAP_VISION) -> tuple[list, dict]:
    q = (f"Transcribe {what} from this image as a cell grid.\n{RULES}\n"
         + (f"A previous plain transcription (may have lost the span structure):\n{hint}\n" if hint else "")
         + "If that table is not visible in the image, return found=false and rows=[].")
    res, out = llm.chat_json(model, [{"role": "user", "content": [{"type": "text", "text": q},
                                                                  llm.image_part(image)]}],
                             GRID_SCHEMA, max_tokens=12000, tag=f"table-grid {what[:30]}")
    rows = [[cell(c["text"], c["rowspan"], c["colspan"], c["header"]) for c in r] for r in res["rows"]] \
        if res.get("found") else []
    return rows, out


def check_table(image: bytes, what: str, rows: list, model: str = llm.STRONG) -> tuple[dict, dict]:
    q = (f"Check this cell-grid transcription of {what} against the image, cell by cell: text, numbers, signs, "
         "emphasis, empty cells, header cells and rowspan/colspan.\n" + RULES +
         "\nverdict = \"match\" only if every cell is right. Otherwise list each concrete issue and return the "
         "fully corrected grid in rows (for \"match\" return the grid unchanged).\n\nTranscription:\n"
         + json.dumps(rows, ensure_ascii=False))
    res, out = llm.chat_json(model, [{"role": "user", "content": [{"type": "text", "text": q},
                                                                  llm.image_part(image)]}],
                             CHECK_SCHEMA, max_tokens=16000, tag=f"table-check {what[:30]}")
    return res, out


def vision_table(image: bytes, what: str, hint: str = "") -> dict:
    """Transcribe and check. Returns {rows, status, issues, cost, first_pass}."""
    rows, o1 = transcribe_table(image, what, hint)
    if not rows:
        return {"rows": [], "status": "not_found", "issues": [], "cost": o1.get("cost") or 0}
    chk, o2 = check_table(image, what, rows)
    cost = (o1.get("cost") or 0) + (o2.get("cost") or 0)
    if chk["verdict"] == "match":
        return {"rows": rows, "status": "accepted (checker agrees)", "issues": [], "cost": cost}
    fixed = [[cell(c["text"], c["rowspan"], c["colspan"], c["header"]) for c in r] for r in chk["rows"]] or rows
    return {"rows": fixed, "status": "needs_final_check (checker corrected the transcription)",
            "issues": chk["issues"], "cost": cost, "first_pass": rows}
