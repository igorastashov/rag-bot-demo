"""Check a failed numerical program and its correction using the real offline IPC worker."""
import json
from types import SimpleNamespace
from unittest.mock import patch

from app import document_agent
from app.agent_tools import Verdict
from app.retrieval import Trace


def check():
    points = [dict(label=label, ref="S1", quote=f"{label}: {v}", value=v) for label,v in (("A","12"),("B","18"))]
    params = dict(points=points, title="Среднее время", unit="с", chart="none")
    actions = iter([("search", dict(query="Время для A и B")),
                    ("python_analysis", dict(params, code="result = sum(values) / 0")),
                    ("python_analysis", dict(params, code="result = mean(values)")),
                    ("finish", dict(answer="Среднее время 15 с.", marks=[], facts=[]))])

    def decide(messages, schema, **kwargs):
        if schema is Verdict:
            return Verdict(decision="ok", finding="Значения и единицы совпадают")
        tool, args = next(actions)
        if tool == "python_analysis" and "mean" in args["code"]:
            observations = json.loads(messages[-1]["content"])["результаты инструментов"]
            assert observations[-1]["tool"] == "python_analysis" and observations[-1]["error"]
        return schema.model_validate(dict(goal="Определить среднее время", requirements=["computation"],
            review="initial" if tool=="search" else "ok", change="continue", finding="Готово. "*80,
            remaining=[dict(task="Выполнить шаг", tool=tool)], function=dict(tool_name_discriminator=tool, **args)))

    doc = SimpleNamespace(id="ref",name="Контроль.txt",pages=None)
    hit = (dict(document_id="ref",name=doc.name,chunk_index=0,page=None), "A: 12\nB: 18")
    events = []
    t = Trace(events.append)
    with patch.object(document_agent,"structured",decide), patch.object(document_agent,"retrieve",return_value=[hit]):
        answer, _ = document_agent.run("qa","Каково среднее время?",[doc],[],t,5)
    assert "15" in answer and "[1]" in answer and len(t.steps["plan-2"]["finding"]) <= 280
    assert [e["python_phase"] for e in events if e["id"]=="tool-2"] == ["inputs","running","error"]
    assert [e["python_phase"] for e in events if e["id"]=="tool-3"] == ["inputs","running","done"]
    assert t.steps["tool-3"]["retry_of"]=="tool-2" and t.steps["tool-3"]["analysis"]["values"]==["15"]
    print("Sandbox rejected dividing by zero, planner received the error, corrected attempt returned 15.")

if __name__ == "__main__":
    check()
