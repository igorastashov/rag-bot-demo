"""Replay distinct input failures through the generic and Python-specific planners."""
import json
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app import document_agent
from app.agent_tools import Finish, Verdict
from app.retrieval import Trace


def check_history():
    def failure(tool, argument, needs_evidence):
        return dict(tool=tool, arguments={"code":argument}, error="ошибка", needs_evidence=needs_evidence)
    missing = failure("python_analysis", "a", True)
    syntax = failure("python_analysis", "b", False)
    second_syntax = failure("python_analysis", "c", False)
    calculator = failure("calculate", "d", True)
    needs_search = document_agent._needs_operand_search
    assert not needs_search([missing, dict(missing, needs_evidence=False)])
    assert not needs_search([syntax, second_syntax])
    assert needs_search([missing, syntax]) and needs_search([syntax, calculator])
    assert not needs_search([missing, dict(tool="python_analysis", result=1), calculator])
    failures = [missing, calculator]
    assert needs_search(failures + [dict(tool="search", reused_search=True, result=[])])
    assert needs_search(failures + [dict(tool="read_page", error="нет страницы")])
    for tool in ("search", "read_page"):
        assert not needs_search(failures + [dict(tool=tool, result=[])])


def replay(second_error, *, at_deadline=False):
    doc = SimpleNamespace(id="coil", name="Катушки.txt", pages=None)
    quotes = ["У синей катушки 17 витков.", "У серой катушки 29 витков."]
    hits = [(dict(document_id=doc.id, name=doc.name, chunk_index=0, page=None), "\n".join(quotes))]
    inputs = [dict(value=v, quote=q) for v,q in zip(("17","29"),quotes)]
    queries, calls = [], []
    clock = [0]
    programs = []
    def register(groups, sources, *args, **kwargs):
        queries.append(groups[0][1])
        sources[0]["verified_inputs"] = inputs.copy()
        return [dict(query=groups[0][1], цитаты=[
            dict(input_ref=f"S1.{i}", ref="S1", цитата=q) for i,q in enumerate(quotes,1)])]
    def step(schema, name, args):
        plan = [dict(tool=name, task="Сверить намотку")]
        if name == "search":
            plan.append(dict(tool="python_analysis", task="Вычислить разницу"))
        return schema.model_validate(dict(goal="Разница в числе витков", requirements=["computation"],
            review="ok", change="continue", finding="", remaining=plan,
            function=dict(tool_name_discriminator=name, **args)))
    def program(stage):
        points = [dict(ref="S1.1",label="синяя"),dict(ref="S1.2",label="серая")]
        code = "result = values[1] - values[0]"
        if stage == 1:
            code += " * 1.683"
        elif stage == 2:
            if second_error == "binding":
                points[0]["value"] = "29"
            else:
                code = "result = ("
        return dict(points=points, code=code, title="Разница", unit="витки", chart="none")
    def choose(messages, schema, **kwargs):
        if schema is Finish:
            return Finish(answer="Для сравнения исходных сведений пока недостаточно.",
                          answer_kind="insufficient_evidence",citations=[],facts=[],confidence="low")
        if schema is Verdict:
            return Verdict(decision="ok",finding="Недостающие сведения обозначены.")
        stage = len(calls)
        if schema.__name__ == "DocumentProgram":
            calls.append("direct_python")
            return schema.model_validate(program(stage))
        if stage == 2:
            calls.append("generic_python")
            return step(schema, "python_analysis", program(stage))
        calls.append("search")
        return step(schema, "search", dict(query=("Паспорт катушек" if not stage else "Обе обмотки стенда"),
            targets=[dict(document="D1",query=("Первичный замер" if not stage else "Контроль намотки"))]))
    def socket_response(data):
        payload = json.loads(data)
        programs.append(payload["code"])
        reply = {"values":["12"], "labels":[]} if payload["code"].endswith("values[0]") else {"error":"SyntaxError"}
        connection.makefile.return_value = BytesIO(json.dumps(reply).encode())
    connection = MagicMock()
    connection.sendall.side_effect = socket_response
    def emit(event):
        if at_deadline and event["id"] == "tool-3" and event.get("outcome") == "error":
            clock[0] = 365
        if event["id"] == "tool-5" and event.get("python_phase") == "done":
            clock[0] = 500
    with patch.object(document_agent, "monotonic", side_effect=lambda:clock[0]), \
         patch.object(document_agent, "structured", side_effect=choose), \
         patch.object(document_agent, "retrieve", return_value=hits), \
         patch.object(document_agent, "summarize_searches", side_effect=register), \
         patch.object(document_agent.analysis_client, "available", return_value=True), \
         patch.object(document_agent.analysis_client.socket, "socket") as ipc:
        ipc.return_value.__enter__.return_value = connection
        trace = Trace(emit)
        document_agent.run("offline", "Найди разницу в числе витков.", [doc], [], trace, 5)
    assert calls[:3] == ["search","direct_python","generic_python"], calls
    assert "1.683" in trace.steps["tool-2"]["detail"]
    if second_error == "binding":
        assert quotes[0] in trace.steps["tool-3"]["detail"]
    if at_deadline:
        assert trace.steps["plan-4"]["available"] == ["finish"]
        assert len(queries) == 1
        return
    assert calls[3:] == ["search","direct_python"], calls
    assert trace.steps["plan-4"]["available"] == ["search"]
    assert len(set(queries)) == 2
    assert trace.steps["tool-5"]["analysis"]["values"] == ["12"]
    assert len(programs) == (1 if second_error=="binding" else 2)
    errors = [o for o in trace.checkpoint["observations"] if "error" in o]
    assert [o["needs_evidence"] for o in errors] == [True, second_error=="binding"]


if __name__ == "__main__":
    check_history()
    replay("binding")
    replay("syntax")
    replay("binding", at_deadline=True)
    print("Distinct calculation failures require evidence, allow repair and fresh search, and preserve the finish deadline.")
