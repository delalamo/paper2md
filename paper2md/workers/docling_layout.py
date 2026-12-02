"""Layout-only Docling pass: figure and caption boxes for one PDF.

Run in the local model environment (paper2md.runtime, Docling 2.150.1):
    <model env python> docling_layout.py in.pdf out.json
Output: {"pages": {n: [w, h]}, "pictures": [...], "captions": [...], "formulas": [...]} with boxes in
PDF points, top-left origin. No OCR, tables, formulas or image export: only the layout model.
"""
import json
import sys
import time
from importlib.metadata import version

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DocItemLabel


def box(prov, doc):
    h = doc.pages[prov.page_no].size.height
    b = prov.bbox.to_top_left_origin(page_height=h)
    return {"page": prov.page_no, "l": b.l, "t": b.t, "r": b.r, "b": b.b}


def main(src, dst):
    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.do_table_structure = False
    opts.do_formula_enrichment = False
    opts.do_picture_description = False
    opts.do_picture_classification = False
    opts.generate_picture_images = False
    opts.generate_page_images = False
    opts.accelerator_options = AcceleratorOptions(num_threads=4, device=AcceleratorDevice.AUTO)
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    t0 = time.monotonic()
    res = conv.convert(src, raises_on_error=False)
    doc = res.document
    pics = []
    for i, p in enumerate(doc.pictures):
        pics.append({"index": i, "boxes": [box(pr, doc) for pr in p.prov],
                     "caption": p.caption_text(doc) or ""})
    caps = [{"text": t.text, "boxes": [box(pr, doc) for pr in t.prov]}
            for t in doc.texts if t.label == DocItemLabel.CAPTION]
    forms = [{"text": t.text, "boxes": [box(pr, doc) for pr in t.prov]}
             for t in doc.texts if t.label == DocItemLabel.FORMULA]
    out = {"docling_version": version("docling"), "status": res.status.value,
           "seconds": round(time.monotonic() - t0, 1),
           "pages": {str(k): [v.size.width, v.size.height] for k, v in doc.pages.items()},
           "pictures": pics, "captions": caps, "formulas": forms, "schema": 2}
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
