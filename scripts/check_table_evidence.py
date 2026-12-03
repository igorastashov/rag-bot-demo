"""Check column provenance on an OCR-layer standard and reject a chart as a ruled table."""
import argparse
from contextlib import closing, nullcontext
from io import BytesIO
from pathlib import Path
import sqlite3
from unittest.mock import patch

import pdfplumber
import pypdfium2 as pdfium

from app.table_evidence import table_text
from app.document_outline import locate_numbers


def check_page_navigation():
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE passages (doc TEXT, page INT, seq INT, body TEXT)")
        record = "Камера K42\nЭкспозиция 1,30 с"
        rows = [("A", 1, 1, "Камера K42"), ("A", 2, 1, "Сеанс 1,3"),
                ("A", 3, 1, record + "\nПоказания 42,00 1,30"), ("B", 4, 1, "K42, 1.3 seconds")]
        db.executemany("INSERT INTO passages VALUES (?, ?, ?, ?)", rows)
        with patch("app.document_outline.passages.index", return_value=nullcontext(db)):
            assert locate_numbers("s", "A", "K42, экспозиция 1.3 с") == {3: record}
            assert not locate_numbers("s", "A", "Найди камеру K42")


def grid(file, number):
    with pdfplumber.open(file, pages=[number]) as doc, pdfium.PdfDocument(file) as raster:
        page = raster[number-1]
        bitmap = page.render(scale=2000/max(page.get_size()))
        try:
            buf = BytesIO()
            bitmap.to_pil().convert("RGB").save(buf,format="JPEG",quality=91)
            return table_text(doc.pages[0],buf.getvalue())
        finally:
            bitmap.close()
            page.close()


if __name__ == "__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("standard",type=Path)
    args.add_argument("report",type=Path)
    files=args.parse_args()
    check_page_navigation()
    rows=[line.split(" | ") for line in grid(files.standard,3).splitlines()]
    assert "6Н" in rows[0][2] and "6G" in rows[0][3] and "Номин." in rows[0][3]
    assert ["16","1,5","14,43","14,50","+0,19","+0,22","+0,30"] in rows
    assert not grid(files.report,2)
    print("Scanned merged headings, grounded row and chart exclusion OK")
