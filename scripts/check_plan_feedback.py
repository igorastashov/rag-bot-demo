"""Replay a verifier correction using the production agent loop and strict schemas."""
import json
from types import SimpleNamespace
from unittest.mock import patch

from app import document_agent
from app.agent_tools import Verdict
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


if __name__ == "__main__":
    check()
    check_new_evidence()
