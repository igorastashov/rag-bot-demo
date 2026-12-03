"""Replay a verifier correction using the production agent loop and strict schemas."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from httpx import ReadTimeout

from app import document_agent, passages
from app.agent_tools import Finish, MissingOperand, Operand, Verdict, _operand
from app.retrieval import Trace


def check():
    doc = SimpleNamespace(id="test", name="Ведомость.txt", pages=None)
    trace = Trace(lambda _: None)
    question = "Каков оборот в ноябре?"
    decisions = [
        ("initial", "initial", "", "search", {"query": "оборот ноября"}),
        ("ok", "continue", "Строка ноября найдена.", "finish", {"answer":"Оборот 90 рублей [1]."}),
        ("feedback", "replace", "Проверка обнаружила значение из октября.", "search", {"query": "ноябрь оборот 60"}),
        ("ok", "shorten", "Цитата указывает 60 рублей.", "finish", {"answer":"Оборот 60 рублей [1]."}),
    ]
    verdicts = iter([("feedback", "В строке ноября 60 рублей, а 90 относится к октябрю."),
                     ("ok", "Ноябрь и 60 рублей совпадают с ведомостью.")])
    sequence = iter(decisions)

    def route(messages, schema, **kwargs):
        if schema is Verdict:
            status, finding = next(verdicts)
            return Verdict(decision=status, finding=finding)
        verdict, change, finding, tool, args = next(sequence)
        payload = json.loads(messages[-1]["content"])
        if change == "replace":
            assert payload["результаты инструментов"][-1]["error"].startswith("В строке ноября 60")
            assert payload["предыдущий план"][0]["tool"] == "finish"
        if tool == "finish":
            args.update(facts=[], marks=[{"source":1,"quote":"Ноябрь 60 рублей"}])
        return schema.model_validate({"goal":"Найти оборот за ноябрь", "review":verdict,
            "finding":finding,"change":change,"remaining":[{"task":"Проверить ведомость","tool":tool}],
            "function":{"tool_name_discriminator":tool,**args}})

    hit = ({"document_id":"test", "name":doc.name,"page":None,"chunk_index":0},"Октябрь 90 рублей. Ноябрь 60 рублей.")
    with patch.object(document_agent, "structured", route), patch.object(document_agent, "retrieve", return_value=[hit]):
        answer, sources = document_agent.run("test",question,[doc],[],trace,5)
    assert answer == "Оборот 60 рублей [1]." and len(sources) == 1
    assert trace.steps["tool-2"]["outcome"] == "error"
    assert trace.steps["plan-3"]["change"] == "replace" and trace.steps["plan-3"]["reviews"] == "tool-2"
    assert trace.steps["tool-4"]["verdict"] == "ok"
    print("Rejected draft, feedback in next state, revised tool, accepted answer OK")


def check_new_evidence():
    doc = SimpleNamespace(id="route", name="Карта.pdf", pages=1)
    draft = dict(answer="Переход занимает 8 минут [1].", facts=[], marks=[])
    sequence = iter([("search", dict(query="время перехода")), ("finish", draft),
                     ("read_page", dict(document="D1",page=1,region="full",focus="Проверить подпись")),
                     ("finish", draft)])

    def decide(messages, schema, **kwargs):
        if schema is Verdict:
            evidence = json.loads(messages[-1]["content"])
            assert [s["номер"] for s in evidence["источники"]] == [1, 2]
            return Verdict(decision="ok", finding="Подпись подтверждена на оригинале.")
        tool, args = next(sequence)
        return schema.model_validate(dict(goal="Прочитать подпись", requirements=["original_page"],
            review="ok", change="continue", finding="", remaining=[dict(task="Проверить схему", tool=tool)],
            function=dict(tool_name_discriminator=tool, **args)))

    text = "Время перехода 8 минут"
    hit = (dict(document_id=doc.id,name=doc.name,page=1,chunk_index=0),text)
    page = dict(kind="page",page=1,region="full",visual=text,layout=text,text=text,reading_method="OCR")
    trace = Trace(lambda _: None)
    with patch.object(document_agent,"structured",decide), patch.object(document_agent,"retrieve",return_value=[hit]), \
         patch.object(document_agent,"outline",return_value=({},{})), patch.object(document_agent,"inspect_page",return_value=page):
        answer, sources = document_agent.run("unit","Сколько занимает переход?",[doc],[],trace,5)
    assert trace.steps["tool-2"]["outcome"] == "error" and trace.steps["tool-4"]["verdict"] == "ok"
    assert "[1]" in answer and "[2]" in answer and sources[1]["kind"] == "page"
    print("Same draft rechecked after new evidence, with the inspected original cited")


def check_row_boundaries():
    text = "☀ Архив\nПартия К | 2021 | 12 756,604 | 38 проб\nПартия Л | 7 проб"
    start, stop = text.index("756"), text.index("38") + 1
    hits = [{"doc": "lab", "seq": 1, "body": text[start:stop]}]
    with TemporaryDirectory() as temp, patch.object(passages, "folder", return_value=Path(temp)):
        rows = [(text[:start+4], "lab", 0, 1, 0, start+4),
                (text[start:stop], "lab", 1, 1, start, stop),
                (text[stop-2:], "lab", 2, 1, stop-2, len(text)),
                ("Заголовок следующей страницы", "lab", 3, 2, len(text)+2, len(text)+29)]
        passages.publish("t", "lab", rows)
        (left, right), full = passages.complete_rows("t", hits)["lab", 1]
        assert full == "Партия К | 2021 | 12 756,604 | 38 проб" == text[left:right]
        assert ("lab", 3) not in passages.complete_rows("t", [dict(doc="lab", seq=3, body=rows[-1][0])])
    print("Recovered full table row and exact offsets in an existing index")


def check_selection_fallback():
    doc = SimpleNamespace(id="office", name="Расписание.txt", pages=None)
    hit = (dict(document_id=doc.id, name=doc.name, page=None, chunk_index=0), "Архив открыт по средам.")
    goal = "Назвать день работы архива"
    trace = Trace(lambda _: None)
    drafts = iter(["По средам [99].", "По средам [1]."])
    def decide(messages, schema, **kwargs):
        if schema is Finish:
            return Finish(answer=next(drafts), marks=[], facts=[])
        if schema is Verdict:
            checks = json.loads(messages[-1]["content"])
            assert [row["номер"] for row in checks["источники"]] == [1]
            return Verdict(decision="ok", finding="Расписание указывает среду.")
        if trace.steps.get("tool-1"):
            raise ReadTimeout("No decision from provider")
        return schema.model_validate(dict(goal=goal, review="initial", change="initial", finding="",
            remaining=[dict(task=goal, tool="search")],
            function=dict(tool_name_discriminator="search", query="день работы архива")))
    with patch.object(document_agent,"structured",decide), patch.object(document_agent,"retrieve",return_value=[hit]):
        answer, _ = document_agent.run("test", "В какой день открыт архив?", [doc], [], trace, 5)
    assert trace.steps["tool-2"]["outcome"] == "error" and "номера" in trace.steps["tool-2"]["detail"]
    assert answer == "По средам [1]." and trace.steps["tool-3"]["verdict"] == "ok"
    print("Fallback draft with invented citation rejected, corrected draft went through the normal verifier")


def check_missing_operands():
    doc = SimpleNamespace(id="meter", name="Журнал.pdf", pages=3)
    hit = (dict(document_id=doc.id,name=doc.name,page=2,chunk_index=0), "Время цикла начало строки обрезано")
    original = "Февраль 12 минут\nМарт 16 минут"
    page = dict(kind="page", page=2, region="full", visual=original, layout=original, text=original, reading_method="OCR")
    def delta(ref):
        return dict(operation="subtract", unit="мин", left=dict(ref=ref, quote="Март 16 минут",value="16"),
                    right=dict(ref=ref, quote="Февраль 12 минут",value="12"))
    seq = iter([("search",dict(query="цикл февраль март")), ("calculate",delta("S1")), ("calculate",delta("S1")),
                ("read_page",dict(document="D1", page=2,region="full", focus="Значения по обоим месяцам")),
                ("calculate",delta("S2")), ("finish",dict(answer="Рост составил 4 минуты [2].", facts=[], marks=[]))])
    def decide(messages, schema, **kwargs):
        if schema is Verdict:
            return Verdict(decision="ok",finding="Оба числа из журнала.")
        tool, args = next(seq)
        model = schema.model_json_schema()
        if tool == "read_page":
            assert "Calculate" not in str(model["properties"]["function"])
            assert "PythonAnalysis" not in str(model["properties"]["function"])
        if tool == "calculate":
            assert "Calculate" in str(model["properties"]["function"])
        return schema.model_validate(dict(goal="Сравнить длительности", requirements=["computation"], review="ok",
            change="continue",finding="", remaining=[dict(task="Сверить измерения", tool=tool)],
            function=dict(tool_name_discriminator=tool, **args)))
    trace = Trace(lambda _: None)
    with patch.object(document_agent,"structured",decide), patch.object(document_agent,"retrieve",return_value=[hit]), \
         patch.object(document_agent,"outline",return_value=({},{})), patch.object(document_agent,"inspect_page",return_value=page):
        answer, _ = document_agent.run("test","На сколько выросло время цикла?",[doc],[],trace,5)
    assert answer == "Рост составил 4 минуты [2]."
    assert trace.steps["tool-3"]["outcome"] == "error" and trace.steps["tool-5"]["calculation"]["value"] == "4"
    assert trace.steps["tool-3"]["operand"] == dict(ref="S1", quote="Март 16 минут", value="16")
    print("Two missing-operand failures require new evidence before the next calculation")


def check_wrapped_quote():
    body = "К апрелю 27 мест\nподготовили для группы.\nВ резерв передали 18 мест."
    quote = "27 мест подготовили для группы"
    def operand(value):
        return _operand(Operand(ref="S1", value=value, quote=quote), [dict(text=body)], {}, "")
    value, proof = operand("27")
    assert value == 27 and proof["quote"] == "27 мест\nподготовили для группы"
    for wrong in ("18", "7"):
        try:
            operand(wrong)
        except MissingOperand:
            continue
        raise AssertionError(f"Accepted neighbour or partial token {wrong}")
    print("Wrapped exact quote accepts only the enclosed full number")


def check_final_budget(elapsed, expect_verified):
    doc = SimpleNamespace(id="store", name="Склад.txt", pages=None)
    now = [100.]
    calls = []
    def retrieve(*args):
        now[0] += elapsed
        return [(dict(document_id=doc.id, name=doc.name, page=None, chunk_index=0), "Коробки хранятся в подвале.")]
    def route(messages, schema, **kwargs):
        if schema in (Finish, Verdict):
            calls.append((schema, kwargs["timeout"]))
            now[0] += 20
            if schema is Finish:
                return Finish(answer="В подвале [1].", marks=[], facts=[])
            return Verdict(decision="ok", finding="Место подтверждено складской ведомостью.")
        return schema.model_validate(dict(goal="Установить место хранения", review="initial", change="initial", finding="",
            remaining=[dict(task="Найти место хранения", tool="search")],
            function=dict(tool_name_discriminator="search", query="место хранения")))
    trace = Trace(lambda _: None)
    with patch.object(document_agent, "structured", route), patch.object(document_agent, "retrieve", retrieve), \
         patch.object(document_agent, "monotonic", lambda: now[0]):
        answer, _ = document_agent.run("test", "Где хранятся коробки?", [doc], [], trace, 5)
    if expect_verified:
        assert calls == [(Finish, 59), (Verdict, 39)] and answer == "В подвале [1]."
    else:
        assert all(schema is not Verdict for schema, _ in calls) and "В подвале" not in answer
        assert len(calls) == (0 if elapsed >= 420 else 1) and "время" in answer
    print("Finalization clock", elapsed, "seconds, verified:", expect_verified)


if __name__ == "__main__":
    check()
    check_new_evidence()
    check_row_boundaries()
    check_selection_fallback()
    check_missing_operands()
    check_wrapped_quote()
    check_final_budget(361, True)
    check_final_budget(410, False)
    check_final_budget(450, False)
