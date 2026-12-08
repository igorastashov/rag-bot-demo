"""Exercise Russian FTS migration, exact feature boundaries and hybrid provenance."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app import lexical, passages


def check_lexical():
    with TemporaryDirectory() as temp, patch.object(passages, "folder", lambda sid: Path(temp)/sid):
        page = "📏 В Санкт-Петербурге проверили вентиляторами стенд RX-17. Порог −0,75 кПа."
        other = "Вентилятор RX-170 обследовала Инна. Новый порог 0,75 кПа."
        # publish uses the original SQLite schema. First simultaneous searches
        # should migrate this corpus once and preserve its original locations.
        passages.publish("one", "log", [(page, "log", 0, 3, 100, 100+len(page)),
                                        (other, "log", 1, 4, 400, 400+len(other))])
        passages.publish("one", "other", [("RX-17", "other", 0, 1, 0, 5)])
        query = "вентилятора Санкт-Петербург RX-17 −0,75"
        with ThreadPoolExecutor(2) as pool:
            first, second = list(pool.map(lambda _: passages.bm25("one", ["log"], query, 8), range(2)))
        assert first == second and [h["seq"] for h in first] == [0, 1], first
        labels = [(m["term"], page[m["start"]-100:m["stop"]-100]) for m in first[0]["matches"]]
        assert ("вентилятор", "вентиляторами") in labels and ("санкт-петербург", "Санкт-Петербурге") in labels
        assert ("rx-17", "RX-17") in labels and ("-0.75", "−0,75") in labels
        assert all(m["term"] not in {"rx-17","-0.75"} for m in first[1]["matches"])
        assert passages.bm25("one", ["log"], "ИНН", 8) == []
        assert passages.bm25("two", ["log"], query, 8) == []
        assert list(lexical.query_terms(["сырьём сырье СЫРЬЁ"])) == ["сырье"]
        assert {"2022", "2024", "2022-2024"} == set(lexical.query_terms(["2022–2024"]))
        assert "кз-19" in lexical.query_terms(["КЗ‑19"])
        assert list(lexical.query_terms(["0,72 0.72"])) == ["0.72"]
        broken = "Термо-\nметрами измеряли температуру. Петропавловск-\nКамчатский принял груз."
        passages.publish("one", "dispatch", [(broken,"dispatch",0,1,0,len(broken))])
        for query, surface in [("термометр", "Термо-\nметрами"), ("Петропавловск-Камчатский", "Петропавловск-\nКамчатский")]:
            hit, = passages.bm25("one", ["dispatch"], query, 3)
            assert any(broken[m["start"]:m["stop"]] == surface for m in hit["matches"])
        phrase = "Остров и маяк. На острове появился маяк."
        passages.publish("one","literal",[(phrase,"literal",0,1,20,20+len(phrase))])
        hit, = passages.bm25("one", ["literal"], "«остров и маяк»", 8)
        matched = [m for m in hit["matches"] if m["term"] == "«остров и маяк»"]
        assert [(m["start"],m["stop"]) for m in matched] == [(20,20+len("Остров и маяк"))]


def check_fusion():
    from app import retrieval

    bodies = ["Синий маяк RX-17.", "Жёлтый фонарь.", "Туман рассеивается."]
    with TemporaryDirectory() as temp, patch.object(passages, "folder", lambda sid: Path(temp)/sid):
        passages.publish("test", "field", [(body, "field", n, n+1, n*40, n*40+len(body)) for n,body in enumerate(bodies)])
        def semantic(sid, names, vectors):
            ranks = [[1,0],[0,1]]
            return "l2", [[dict(doc="field", seq=i, page=i+1, body=bodies[i], score=j/10)
                           for j,i in enumerate(order)] for order in ranks]
        calls = []
        def model(instruction, payload, tokens, expected):
            calls.append(expected)
            return {"queries":["огонь на побережье"],"terms":["огонь","ZZ-999"]} if expected is dict else [2,1]
        trace = retrieval.Trace(lambda event: None)
        with patch.object(retrieval, "_model_json", model), patch.object(retrieval, "_semantic", semantic), \
             patch.object(retrieval, "encode_texts", lambda queries:[[0.0] for _ in queries]), \
             patch.object(retrieval.reranker, "score_passages", return_value=([-4.5, 2.0], "cuda")):
            result = retrieval.retrieve("test","маяк",[],{"field":"Полевой журнал"},trace,1,"Откуда виден RX-17?")
            planned_trace = retrieval.Trace(lambda event: None)
            planned = retrieval.retrieve("test", "маяк", [], {"field":"Полевой журнал"}, planned_trace,
                                         1, "Откуда виден RX-17?",
                                         expansion={"queries":["огонь на побережье"],"terms":["огонь","ZZ-999"]})
        assert calls == [dict]
        assert planned == result
        assert planned_trace.steps["queries"]["queries"] == trace.steps["queries"]["queries"]
        lexical_group, = trace.steps["lexical"]["groups"]
        assert "rx-17" in lexical_group["terms"] and "zz-999" not in lexical_group["terms"]
        assert len(trace.steps["semantic"]["groups"]) == 2
        both = next(h for h in trace.steps["fusion"]["hits"] if h["chunk_index"]==0)
        assert both["search"]["channels"] == ["bm25","vector"] and both["span"] == [0,len(bodies[0])]
        assert len(both["search"]["origins"]) == 3
        assert abs(both["score"]-sum(1/(60+o["rank"]) for o in both["search"]["origins"])) < 1e-10
        top = trace.steps["rerank"]["hits"][0]
        assert (top["rrf_rank"], top["rank"], top["score"]) == (2, 1, 2.0) and result[0][1] == bodies[1]
        assert result[0][0]["search"]["channels"] == ["vector"]


if __name__ == "__main__":
    check_lexical()
    check_fusion()
    print("Russian FTS migration, source offsets, isolated scopes, hybrid ranks and provenance: OK")
