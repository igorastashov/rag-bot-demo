"""Check sentence boundaries, overlap and mapping stored ranges to actual page words."""
from unittest.mock import patch

from app import index_marks, page_marks
from app.pdf_ingestion import chunk_spans, legacy_chunk_spans


def check():
    sample = "  Компания А. Б. Смирнова открыла филиал в г. Томске. Здесь работают 32 инженера. "
    text = sample * 100 + "\n\n" + "я" * 2200
    for body in (text, "   ", "🙂 Так. " * 2000, "a\n" * 3000):
        spans = list(chunk_spans(body))
        seen = set()
        for i,(a,b) in enumerate(spans):
            assert 0 <= a < b <= len(body) and b-a <= 2000
            assert i == 0 or (b>spans[i-1][1] and a>spans[i-1][0] and spans[i-1][1]-a<=200)
            seen.update(range(a,b))
        assert all(c.isspace() or i in seen for i,c in enumerate(body))
    sentences = sample * 100
    spans = list(chunk_spans(sentences))
    assert all(sentences[b-1] == '.' for _,b in spans)
    assert any(right[0] < left[1] for left,right in zip(spans,spans[1:]))
    assert spans != list(legacy_chunk_spans(sentences))
    table = "Таблица 2\nРазмер\tМасса\n"
    table += "\n".join(f"Строка {i}\t{i*2}\t{i*3}" for i in range(20))+"\nПримечание: серия 2."
    source = ("Введение. " * 185) + "\n\n" + table + "\n\n" + sample*22
    assert any(table in source[a:b] for a,b in chunk_spans(source))
    csv = "\n".join("Данные;2024;"+str(i) for i in range(410))
    assert all(not a or csv[a-1]=='\n' for a,b in chunk_spans(csv,tabular=True))
    assert all(b==len(csv) or csv[b]=='\n' for a,b in chunk_spans(csv,tabular=True))

    text = "Клапан закрыт. Этап проверки. Клапан открыт."
    left, right = text.index("Этап"), text.index(" Клапан открыт")
    doc = {"text":text,"chunks":[{"seq":0,"page":1,"start":0,"stop":right},
                                 {"seq":1,"page":1,"start":left,"stop":len(text)}]}
    words = [(w, i*.1,0,(i+1)*.1,.1) for i,w in enumerate(text.split())]
    with patch.object(index_marks.passages,"read_document",return_value=doc), patch.object(index_marks,"page_words",return_value=words):
        marks = index_marks.page_index("s","d",1)
        assert marks["mapped"] == marks["total"] == 6
        assert any(g["chunks"] == (0,1) and g["layer"]=="index" for g in marks["marks"])
        wanted = text.rindex("Клапан")
        search = index_marks.page_index("s","d",1,1,["bm25","vector"],[(wanted,wanted+6)],[(left,len(text))],True)
        yellow = [box for g in search["marks"] if g["layer"]=="bm25" for box in g["boxes"]]
        assert len(yellow)==1 and yellow[0][0]==.4
    assert index_marks._align(["предел","предел"],["предел","предел","предел"]) == {}
    chart = "Уровень\nВесна\n18,2\nОсень\n24,6"
    quote = chart[chart.index("Весна"):]
    chart_doc = {"text":chart,"chunks":[{"page":1,"start":0,"stop":len(chart)}]}
    labels = [("Уровень",.1,.1,.19,.12),("Весна",.15,.85,.23,.87),("18,2",.15,.54,.22,.56),
              ("Осень",.65,.85,.73,.87),("24,6",.65,.26,.72,.28)]
    with patch.object(index_marks.passages,"read_document",return_value=chart_doc),patch.object(page_marks,"page_words",return_value=labels):
        marked=page_marks.locate("s","d",1,[quote],"","full",True,quote_spans=[(chart.index("Весна"),len(chart))])
        assert [x["text"] for x in marked["marks"]]==quote.splitlines() and marked["mode"]=="quotes"
    entries = ["Начало", *(["12","1"]*15), "Конец"]
    assert index_marks._align(entries, ["Обложка", *entries]) == {i:i+1 for i in range(len(entries))}
    ambiguous = index_marks._align(entries, ["Начало","12","1", *entries[1:]])
    assert 15 not in ambiguous
    # Identical reading order includes all repeated coordinates, even strings longer
    # than the alignment window. A PDF wrap with a control character ends a word.
    text = "А\x02Б " + "1 2 " * 18
    raw_words = ["А","Б", *("1 2 "*18).split()]
    physical = [(w,i*.02,0,(i+1)*.02,.04) for i,w in enumerate(raw_words)]
    doc = {"text":text,"chunks":[{"seq":0,"page":1,"start":0,"stop":len(text)}]}
    with patch.object(index_marks.passages,"read_document",return_value=doc), patch.object(index_marks,"page_words",return_value=physical):
        marked = index_marks.page_index("s","d",1,0,["vector"],[],[],True)
        assert marked["total"] == marked["mapped"] == len(raw_words)
        assert marked["marks"] == [{"chunks":(0,),"layer":"vector",
                                   "boxes":[[round(v,5) for v in w[1:]] for w in physical]}]
    mismatched = {"text":"PNK-74 - 68 EUR","chunks":[{"seq":0,"page":1,"start":0,"stop":15}]}
    physical = [(w,i*.08,.1,(i+1)*.08,.12) for i,w in enumerate(["PNK/74","+","68","EUR"])]
    with patch.object(index_marks.passages,"read_document",return_value=mismatched), patch.object(index_marks,"page_words",return_value=physical):
        result = index_marks.page_index("s","d",1,0,["bm25"],[(0,6),(7,15)],[],True)
        assert result["total"] and not result["marks"]
        raw = index_marks.page_index("s","d",1)
        assert raw["mapped"] == 1  # EUR matches; both the code and the signed number differ.
    words = [("+68",.10,.18,.14,.20), ("EUR",.15,.18,.19,.20),
             ("PNK/74",.20,.18,.28,.20), ("Дальняя",.10,.64,.16,.66), ("строка.",.17,.64,.24,.66)]
    with patch.object(page_marks,"page_words",return_value=words):
        def marked(quote):
            return page_marks.locate("s","d",1,[quote],"","full",exact_only=True)["marks"]
        assert marked("+68 EUR") and marked("PNK/74")
        for quote in ("-68 EUR", "68 EUR","PNK-74","PNK/74\nДальняя строка.","PNK/74 Дальняя строка."):
            assert not marked(quote),quote
        words[3:] = [("Следующая",.10,.205,.18,.225),("строка.",.19,.205,.25,.225)]
        assert marked("PNK/74\nСледующая строка.")
        words[:] = [("0,375",.1,.2,.2,.25),("LMP/93",.24,.2,.34,.25)]
        assert marked("0,375") and marked("LMP/93")
        for quote in ("0","375","LMP","93"):
            assert not marked(quote), quote
    quote = "Первый рейс 14. Последний рейс 27."
    doc = {"text":quote, "chunks":[{"seq":0,"page":1,"start":0,"stop":len(quote)}]}
    rows = [["Первый","рейс","14.","Колонка"], ["Последний","рейс","27.","справа"]]
    words = [(word,x*.08,y*.04,(x+1)*.08,y*.04+.025)
             for y,row in enumerate(rows) for x,word in enumerate(row)]
    with patch.object(index_marks.passages,"read_document",return_value=doc), patch.object(page_marks,"page_words",return_value=words):
        def place(span):
            return page_marks.locate("s","d",1,[quote],"","full",True,quote_spans=[span])["marks"]
        # Two columns whose physical reading order cannot match the whole quote.
        rows_found = place((0,len(quote)))
        assert [x["text"] for x in rows_found] == ["Первый рейс 14.","Последний рейс 27."]
        assert not place((1,len(quote)))
        words[6] = ("−27.", *words[6][1:])
        assert all("27" not in x["text"] for x in place((0,len(quote))))
    print("Sentence and table boundaries, complete source coverage, overlap and separate search marks verified.")


if __name__ == "__main__":
    check()
