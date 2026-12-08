"""Verify exact table evidence against the independent PDF in scripts/fixtures.

Run in the Docling environment with PyMuPDF installed for the independent PDF
coordinate check. An existing Docling JSON export of the fixture can be passed
with --json to exercise the application without loading model weights.
"""
import argparse
from pathlib import Path

import pymupdf
from docling_core.types.doc import DoclingDocument

from tables.rows import build_rows


FIXTURE = Path(__file__).parent / "fixtures" / "docling-lab-tables.pdf"


def parse_fixture():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    return converter.convert(FIXTURE).document


def output_lines(table, page):
    words = [(w[4], *w[:4]) for w in page.get_text("words")]
    size = (page.rect.width, page.rect.height)
    rows = build_rows(table, size, words)
    lines = []
    for row in rows:
        for line in row["lines"]:
            cells = line["cells"]
            text = row["text"][line["start"]:line["stop"]]
            assert cells and all(c["text"] in text for c in cells), (text, cells)
            for c in cells:
                x0, y0, x1, y1 = c["box"]
                assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1, c
            lines.append(cells)
    return lines


def pdf_words_in_box(page, box):
    """Re-open the PDF's independent text layer instead of inspecting Docling's text."""
    w, h = page.rect.width, page.rect.height
    return [word[4] for word in page.get_text("words")
            if box[0] <= (word[0] + word[2]) / (2 * w) <= box[2]
            and box[1] <= (word[1] + word[3]) / (2 * h) <= box[3]]


def check_value(page, lines, parameter, period, column):
    # 17.40 appears five times on this page, including in two adjacent CEDAR cells.
    expected = ["CEDAR", parameter, period, "17.40"]
    matches = [cells for cells in lines if [c["text"] for c in cells] == expected]
    assert len(matches) == 1, (expected, [[c["text"] for c in cs] for cs in lines])
    cells = matches[0]
    for c in cells:
        assert " ".join(pdf_words_in_box(page, c["box"])) == c["text"], c
    # These boundaries come from the physical grid of the test sheet (PDF points).
    xs = [64, 230, 346, 462, 578, 694]
    w, h = page.rect.width, page.rect.height
    for index, cell in [(0, 0), (2, column), (3, column)]:
        x0, y0, x1, y1 = cells[index]["box"]
        row = 1 if index == 2 else 3
        assert xs[cell] <= (x0 + x1) * w / 2 <= xs[cell + 1], (expected, cells[index])
        assert 128 + row * 36 <= (y0 + y1) * h / 2 <= 164 + row * 36, (expected, cells[index])


def check_misplaced_value(table, page):
    # A mistaken structure model can attribute a box containing the right
    # characters to a different cell. An exact native text match is insufficient.
    for wrong_row, wrong_col in ((2, 4), (4, 2), (3, 3)):
        altered = table.model_copy(deep=True)
        grid = {(c.start_row_offset_idx, c.start_col_offset_idx): c for c in altered.data.table_cells}
        target, wrong = grid[3, 2], grid[wrong_row, wrong_col]
        assert target.text == wrong.text == "17.40"
        target.bbox = wrong.bbox.model_copy()
        lines = output_lines(altered, page)
        assert not any([c["text"] for c in cells] == ["CEDAR", "Signal (dB)", "P2", "17.40"]
                       for cells in lines), f"Accepted a duplicate in physical cell {(wrong_row, wrong_col)}"


def check(document):
    by_page = {t.prov[0].page_no: t for t in document.tables}
    assert set(by_page) == {1, 2, 4, 5, 6}, "The narrative on page 3 has no table"
    with pymupdf.open(FIXTURE) as pdf:
        first = output_lines(by_page[1], pdf[0])
        check_value(pdf[0], first, "Signal (dB)", "P2", 2)
        check_value(pdf[0], first, "Torque (Nm)", "P1", 3)
        second = output_lines(by_page[2], pdf[1])
        # 24.64 is under Torque without the second period label. The other
        # subcolumn is explicitly P1; copying P1 or inferring P2 would be false.
        assert all(c["text"] != "24.64" for cells in second for c in cells), second
        # Two independent halves have an identically labelled first column. In
        # particular "57" is the row label on the right, not an attribute of ARM.
        assert not output_lines(by_page[4], pdf[3])
        multi = output_lines(by_page[5], pdf[4])
        assert any([c["text"] for c in cells] == ["EAST", "ARC", "Heat (kW)", "7.0"] for cells in multi)
        assert all(len(cells) >= 4 for cells in multi), "Lost Chamber from a two-part row label"
        assert not output_lines(by_page[6], pdf[5]), "Field/value card treated as a data matrix"
        check_misplaced_value(by_page[1], pdf[0])
    print("Row and column geometry, duplicate values, partial headers and unsupported layouts verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Reuse a Docling JSON produced from the same PDF")
    args = parser.parse_args()
    parsed = DoclingDocument.load_from_json(args.json) if args.json else parse_fixture()
    check(parsed)
