"""Replay a deadline mid-calculation, then a completed and a stalled continuation, offline."""
import json
from types import SimpleNamespace
from unittest.mock import patch

from app import document_agent, rag_pipeline
from app.agent_tools import Verdict
from app.agent_checkpoint import pause_report
from app.retrieval import Trace


def check():
    docs = [SimpleNamespace(id="entry", name="Приёмка.txt", pages=None),
            SimpleNamespace(id="reserve", name="Запас.txt", pages=None)]
    selected_ids = [doc.id for doc in docs]
    question = "Сколько карточек останется, если объединить обе пачки и убрать 4 карточки?"
    query = "число карточек в пачках"
    rows = ["В первой пачке 8 карточек.", "В запасной пачке 13 карточек."]
    hits = [(dict(document_id=doc.id, name=doc.name, chunk_index=0, page=None), row)
            for doc, row in zip(docs, rows, strict=True)]
    clock = 0
    phase = "collect"
    payloads = []
    events = []

    def emit(step):
        nonlocal clock
        events.append(step)
        if step.get("status") != "done":
            return
        if phase == "collect" and step.get("calculation", {}).get("ref") == "C1":
            clock += 430
        if phase == "stall" and step.get("outcome") in {"reused", "error"}:
            clock += 430

    def operand(ref, value, quote):
        return dict(ref=ref, value=value, quote=quote)

    def choose(messages, schema, **options):
        state = json.loads(messages[-1]["content"])
        if schema is Verdict:
            return schema(decision="ok", finding="Обе пачки и вычет из вопроса учтены.")
        payloads.append(state)
        observations = state["результаты инструментов"]
        if not observations or (phase == "stall" and not observations[-1].get("reused_search")):
            tool, args, rest = "search", {"query":query}, ["calculate", "finish"]
        elif phase in {"collect", "stall"}:
            tool, rest = "calculate", ["calculate", "finish"]
            args = dict(operation="add", unit="карточек", left=operand("S1", "8", rows[0]),
                        right=operand("S2", "13", rows[1]))
        elif observations[-1]["result"]["ref"] == "C1":
            tool, rest = "calculate", ["finish"]
            args = dict(operation="subtract", unit="карточек", left=operand("C1", "21", "21 карточек"),
                        right=operand("Q", "4", "убрать 4 карточки"))
        else:
            tool, rest = "finish", []
            args = dict(answer="Останется 17 карточек [C2].", confidence="high", facts=[], citations=[])
        return schema.model_validate(dict(goal="Определить остаток карточек", requirements=["computation"],
            review="ok" if observations else "initial", change="continue" if observations else "initial",
            finding="Расчёт проверен." if observations else "",
            remaining=[dict(tool=t, task={"search":"Найти обе строки","calculate":"Выполнить операцию",
                                          "finish":"Проверить остаток"}[t]) for t in (tool, *rest)],
            function=dict(tool_name_discriminator=tool, **args)))

    def investigate(snapshot=None):
        events.clear()
        payloads.clear()
        return rag_pipeline.prepare_answer("isolated", question, [], document_ids=selected_ids,
                                           resume=snapshot, emit=emit)

    with patch.object(rag_pipeline, "list_documents", side_effect=lambda _: list(docs)), \
            patch.object(document_agent, "monotonic", side_effect=lambda: clock), \
            patch.object(document_agent, "structured", side_effect=choose), \
            patch.object(document_agent.analysis_client, "available", return_value=False), \
            patch.object(document_agent, "retrieve", return_value=hits) as search:
        partial, checkpoint = investigate()
        assert search.call_count == 1 and partial.trace[-1]["outcome"] == "partial"
        assert checkpoint["docs"] == selected_ids and checkpoint["calculations"]["C1"]["value"] == "21"
        assert [s["number"] for s in checkpoint["sources"]] == [1,2]
        assert "21" in partial.content and {q["quote"] for q in partial.citations} == set(rows)
        assert "checkpoint" not in json.dumps(events) and "observations" not in json.dumps(events)
        saved = json.dumps(checkpoint, ensure_ascii=False, allow_nan=False)
        contested = json.loads(saved)
        contested["calculations"]["C2"] = contested["calculations"]["C1"].copy()
        contested["calculations"]["C1"]["review_feedback"] = "Проверьте единицы в двух пачках."
        paused_trace = Trace(lambda _:None)
        interim = pause_report(paused_trace,"Нужна сверка.",contested)
        assert "Проверьте единицы" in interim and "Промежуточный расчёт" not in interim
        assert paused_trace.steps["pause"]["unresolved_calculation"] is True

        # Discovery order changed and a third document arrived. Existing D aliases must still resolve.
        docs.reverse()
        docs.insert(0, SimpleNamespace(id="other", name="Другая запись.txt", pages=None))
        phase = "finish"
        finished, next_checkpoint = investigate(json.loads(saved))
        assert next_checkpoint is None and search.call_count == 1
        first_state = payloads[0]
        assert [row["файл"] for row in first_state["документы"].values()] == ["Приёмка.txt","Запас.txt"]
        assert first_state["реестр ссылок на этот ход"]["[1]"].startswith("D1")
        assert first_state["реестр ссылок на этот ход"]["[2]"].startswith("D2")
        assert first_state["результаты инструментов"][-1]["result"]["ref"] == "C1"
        assert [s["action"] for s in finished.trace if s.get("action")] == ["calculate","finish"]
        second_calc = next(s["calculation"] for s in finished.trace if "calculation" in s)
        assert second_calc["ref"] == "C2" and second_calc["value"] == "17"
        assert "17 карточек" in finished.content and finished.trace[-1]["outcome"] == "verified"
        assert {q["quote"] for q in finished.citations} == set(rows)
        assert [q["document_id"] for q in finished.sources] == selected_ids

        # An alternative branch repeats a saved search, then an already executed calculation.
        phase = "stall"
        for expected_stalls in (1, 2):
            limited, state = investigate(json.loads(saved))
            assert search.call_count == 1
            assert limited.trace[-1]["outcome"] == "partial"
            if expected_stalls == 1:
                assert any(s.get("outcome") == "reused" for s in limited.trace)
                assert state["stalls"] == 1
                saved = json.dumps(state, ensure_ascii=False, allow_nan=False)
            else:
                assert state is None
                assert "Две попытки" in limited.content
                assert any(s.get("action") == "calculate" and s.get("outcome") == "error"
                           for s in limited.trace)


if __name__ == "__main__":
    check()
    print("Agent resume: retriever ran once, source/calculation IDs stable, separate stalled branch terminated")
