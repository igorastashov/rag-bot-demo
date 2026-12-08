"""Compare two physically printed columns and their transposed equivalents."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pdfplumber

from app import column_comparison as cc
from app import page_marks


def check():
    fixture = Path(__file__).with_name("fixtures") / "column-comparison.pdf"
    with patch.object(page_marks,"original",return_value=(fixture,True)):
        table, = page_marks._printed_tables("qa","columns",5)
        quote = "\n".join(" | ".join(" ".join(cell) for cell,_ in row) for row in table[:2])
        words,_ = page_marks._native_words(fixture,5)
        cells = page_marks._quoted_cells(quote,[table],words)
        assert len(cells)==sum(len(row) for row in table[:2]) and cells==page_marks._quoted_cells(quote.replace(" | "," "),[table],words)
        assert not page_marks._quoted_cells(quote,[table,table],words)
        header=quote.splitlines()[0].replace(" | "," ")
        with patch.object(page_marks,"page_words",return_value=words):
            marks=page_marks.locate("qa","columns",5,[header],"","full",exact_only=True)["marks"]
        assert [m["text"] for m in marks]==[" ".join(tokens) for tokens,_ in table[0]]
        with pdfplumber.open(fixture, pages=[5]) as pdf:
            rows = pdf.pages[0].extract_text(layout=True).splitlines()
        a = next(i for i,row in enumerate(rows) if "Sample A" in row)
        b = next(i for i,row in enumerate(rows) if "Night" in row)
        layout_quote = "\n".join(rows[a:b+1]).strip()
        with patch.object(page_marks,"page_words",return_value=[]):
            result = page_marks.locate("qa", "columns", 5, [layout_quote], "", "full", exact_only=True)
            false_quote = layout_quote.replace("Sample A", "Sample Z")
            assert not page_marks.locate("qa", "columns", 5, [false_quote], "", "full", exact_only=True)["marks"]
        layout_mark, = result["marks"]
        assert layout_mark["text"] == " ".join(layout_quote.split())
        assert all(0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 for x0,y0,x1,y1 in layout_mark["boxes"])
    with patch.object(cc,"original",return_value=(fixture,True)):
        def compare(page,a,b):
            return cc.compare("test","survey",page,a,b)[2]
        def refused(page,a,b):
            try:
                compare(page,a,b)
            except ValueError:
                return
            raise AssertionError((page,a,b))
        # Four renditions of one printed spread: three rotations of an asymmetric CropBox.
        original_marks = None
        for page in (1,2,3,4):
            rows = compare(page,"2030","2032")
            assert [(r["quote"],r["delta"]) for r in rows.values()] == [
                ("ALPHA | 12 | 17","5"),("BETA | 0 | 0","0"),
                ("GAP |  | 4",None),("TOTAL | 12 | 21","9")]
            assert "values" not in rows[3]
            assert [m["text"] for m in rows[1]["marks"]] == ["2030","2032","ALPHA","12","17"]
            marks = [coord for r in rows.values() for m in r["marks"] for box in m["boxes"] for coord in box]
            assert all(0<=v<=1 for v in marks)
            if original_marks is None:
                original_marks = marks
                assert abs(marks[0]-112/565) < .001  # Known printed position, independent of extraction.
            assert len(marks)==len(original_marks) and max(abs(a-b) for a,b in zip(marks,original_marks)) < .0001
            selection = SimpleNamespace(rows=[1,2,3],total=4,additive=True)
            partial = cc.selection_results(selection,rows)
            assert partial["суммы выбранных строк по столбцам"] == [None,"21"]
            assert partial["опубликованный итог минус сумма выбранных строк"] == [None,"0"]
            selection.additive = False
            assert "суммы выбранных строк по столбцам" not in cc.selection_results(selection,rows)
            assert [r["delta"] for r in compare(page,"2028","2033").values()] == ["-37","-36"]
            refused(page,"2030","2033")  # Opposite panels, different row headings.
        transposed = compare(5,"Morning","Night")
        assert [(r["quote"],r["delta"]) for r in transposed.values()] == [
            ("Sample A | 0 | 5","5"), ("Sample B | 14 | NO SAMPLE",None)]
        assert [m["text"] for m in transposed[2]["marks"]] == ["Morning","Night","Sample B","14","NO SAMPLE"]
        select = SimpleNamespace(rows=[1,2],total=None,additive=True)
        summary = cc.selection_results(select,transposed)
        assert summary["суммы выбранных строк по столбцам"] == ["14",None]
        assert summary["изменение суммы выбранных строк"] is None
        links = {"R1":2,"R2":3,"reconciliation":1}
        rendered = cc.answer_table(summary,transposed,links,"Morning","Night")
        assert "| Сумма выбранных строк | 14 | неполные данные | вычислить нельзя [1] |" in rendered
        complete = compare(1,"2028","2033")
        summary = cc.selection_results(select,complete)
        assert summary["суммы выбранных строк по столбцам"] == ["81","8"]
        assert summary["изменение суммы выбранных строк"] == "-73"
        assert "| Сумма выбранных строк | 81 | 8 | -73 [1] |" in cc.answer_table(summary,complete,links,"2028","2033")
        assert compare(5,"Evening","Morning")[2]["delta"] is None
        refused(6,"Morning","Night")  # Two grids with identical identifying labels.
        refused(7,"Morning","Night")  # Repeated row label inside a grid.
    print("Tight columns, independent panels, four viewports, transposed rows, missing data and sums verified.")


if __name__ == "__main__":
    check()
