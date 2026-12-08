"""Check exact citations, complete coverage and resuming a partly failed large graph."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app import document_graph as graph
from app import page_marks
from app.document_text import DocumentError


def check():
    text = "\n\n".join("Название проекта и его исполнитель. " * 400 for _ in range(3))
    size = len(text.split("\n\n")[0])
    doc = {"text":text, "chunks":[
        {"seq":i,"page":i+1,"start":i*(size+2),"stop":i*(size+2)+size} for i in range(3)]}
    pages = list(graph._pieces(doc))
    assert "".join(text[p.start:p.stop].strip().replace(" ", "") for p in pages) == "".join(text.split())
    batches = list(graph._blocks(doc))
    assert len(batches) >= 3
    reject = True
    calls = []

    def extract(messages, *_args, **_kwargs):
        body = messages[-1]["content"]
        calls.append(body)
        if reject and body.startswith("1 (стр. 1)"):
            raise RuntimeError("temporary failure")
        return graph.Relations(relations=[graph.Relation(source="Проект",target="Исполнитель",
                                                         relation="поручен",first=1,last=1)])

    events = []
    with TemporaryDirectory() as tmp, patch.object(graph.passages,"folder",return_value=Path(tmp)), \
            patch.object(graph.passages,"read_document",return_value=doc), patch.object(graph,"structured",extract):
        key = "fixture"
        (Path(tmp)/key).mkdir()
        docs = [(key,"Исходный документ",text)]
        assert graph.large_graph(docs)
        try:
            graph.build_document_graph("s",docs,lambda *msg: events.append(msg))
        except DocumentError as e:
            assert f"из {len(batches)}" in str(e)
        else:
            raise AssertionError("An incomplete graph was reported as ready")
        failed = sum(body.startswith("1 (стр. 1)") for body in calls)
        assert events[-1][1:3] == (len(batches)-failed,len(batches))
        reject = False
        calls.clear()
        _, result = graph.build_document_graph("s",docs,lambda *msg: events.append(msg))
        assert len(calls) == failed and events[-1][1:3] == (len(batches),len(batches))
        for fact in result["edges"][0]["facts"]:
            ref = fact["sources"][0]
            assert ref["anchors"] == [text[slice(*ref["span"])]]
            page = doc["chunks"][ref["page"]-1]
            assert page["start"] <= ref["span"][0] < ref["span"][1] <= page["stop"]
        calls.clear()
        assert graph.build_document_graph("s",docs,lambda *_:None)[1] == result and not calls
        subcache = Path(tmp) / "retry"
        subcache.mkdir()
        first_batch = batches[0]
        def malformed_or_small(messages, *_args, **_kwargs):
            size = len(messages[-1]["content"])
            good = size < graph.BLOCK_CHARS * .75
            return graph.Relations(relations=[graph.Relation(
                source="Проект", target="Исполнитель", relation="имеет исполнителя" * 8,
                first=1, last=1 if good else 9999)])
        with patch.object(graph,"structured",malformed_or_small):
            rows = graph._extract_block(key,{**doc,"name":"Документ"},first_batch,subcache)
            assert len(rows) == 2 and rows[0][3]["span"] != rows[1][3]["span"]
        failed_cache = Path(tmp) / "invalid"
        failed_cache.mkdir()
        with patch.object(graph,"structured",side_effect=ValueError("invalid")) as broken:
            try:
                graph._extract_block(key,{**doc,"name":"Документ"},first_batch,failed_cache)
            except ValueError:
                assert 4 <= broken.call_count <= 11 and not list(failed_cache.glob("*.json"))
            else:
                raise AssertionError("Malformed output was counted as a completed block")
        fixed_calls = []
        def addressless(messages, schema, **_kwargs):
            fixed_calls.append(schema)
            if schema is not graph.Claims:
                raise ValueError("Incorrect address from the model")
            return graph.Claims(relations=[graph.Claim(source="Проект",target="Исполнитель",relation="поручен")])
        with patch.object(graph,"structured",addressless):
            rows = graph._extract_block(key,{**doc,"name":"Документ"},first_batch,failed_cache)
            assert fixed_calls.count(graph.Relations) < 7  # At least the root and failed branch used their saved split.
            for *_,ref in rows:
                assert ref["anchors"] == [text[slice(*ref["span"])]]
                assert ref["span"][1]-ref["span"][0] <= 840
    words = [(w, .1, .1, .2, .2) for w in
             "Совет директоров Другая колонка Совет директоров Текст рядом утвердил программу развития".split()]
    with patch.object(page_marks, "page_words", return_value=words):
        result = page_marks.locate("s","fixture",2,["Совет директоров\nутвердил программу развития"],
                                   "", "full", exact_only=True)
    assert not result["marks"]  # A unique second line cannot validate an ambiguous complete citation.
    print("Large document covered, exact page anchors and retry from checkpoints verified.")


if __name__ == "__main__":
    check()
