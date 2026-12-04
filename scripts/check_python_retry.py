"""Check a failed numerical program and its correction using the real offline IPC worker."""
import argparse
import json
from contextlib import nullcontext
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

from app import document_agent, llm_client
from app.agent_tools import Calculate, PythonAnalysis, Verdict, calculate, choice_schema
from app.retrieval import Trace


def check(live_repair=False):
    # Two adjacent decimal cells and a four-digit year must remain separable.
    row = "2022 358,7 734,6"
    pair = Calculate(operation="subtract", left={"ref":"S1","quote":row,"value":"734,6"},
                     right={"ref":"S1","quote":row,"value":"358,7"}, unit="ед.")
    assert calculate(pair, [{"text":row}], {}, "")["value"] == "375.9"
    points = [dict(label=label, ref="S1", quote=f"{label}: {v}", value=v) for label,v in (("A","12"),("B","18"))]
    params = dict(points=points, title="Среднее время", unit="с", chart="none")
    schema = choice_schema((PythonAnalysis,))
    payload = dict(goal="Среднее", review="ok", change="continue", finding="Числа найдены",
                   remaining=[dict(tool="python_analysis", task="Найти среднее")],
                   function=dict(tool_name_discriminator="python_analysis",code="result = mean(values)", **params))
    left, right = json.dumps(payload).split("mean(values)")
    chunks = [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=piece),finish_reason=reason)])
              for piece,reason in [(left,None),("mean(values)"+right,None),("","stop")]]
    drafts = []
    with patch.object(llm_client, "_client") as client, patch.object(llm_client, "monotonic", side_effect=[1,1,2,2]):
        client.with_options.return_value.chat.completions.create.return_value = nullcontext(iter(chunks))
        parsed = llm_client.structured([],schema,on_code=drafts.append)
    assert drafts == ["result = ", parsed.function.code]
    actions = iter([("search", dict(query="Время для A и B")),
                    ("python_analysis", dict(params, code="result = sum(values) / 0")),
                    ("python_analysis", dict(params, code="result = mean(values)")),
                    ("finish", dict(answer="Среднее время 15 с.", confidence="high", citations=[dict(source=1,doc_id="D1",quote="A: 12\nB: 18")], facts=[]))])

    def decide(messages, schema, **kwargs):
        if live_repair and t.steps.get("tool-2", {}).get("outcome") == "error":
            return llm_client.structured(messages, schema, **kwargs)
        if schema is Verdict:
            return Verdict(decision="ok", finding="Значения и единицы совпадают")
        tool, args = next(actions)
        if tool == "python_analysis" and "mean" in args["code"]:
            observations = json.loads(messages[-1]["content"])["результаты инструментов"]
            assert observations[-1]["tool"] == "python_analysis" and observations[-1]["error"]
        return schema.model_validate(dict(goal="Вычислить среднее время в Python", requirements=["computation"],
            review="initial" if tool=="search" else "ok", change="continue", finding="Готово. "*80,
            remaining=[dict(task="Выполнить шаг", tool=tool)], function=dict(tool_name_discriminator=tool, **args)))

    doc = SimpleNamespace(id="ref",name="Контроль.txt",pages=None)
    hit = (dict(document_id="ref",name=doc.name,chunk_index=0,page=None), "A: 12\nB: 18")
    events = []
    t = Trace(events.append)
    with patch.object(document_agent,"structured",decide), patch.object(document_agent,"retrieve",return_value=[hit]):
        answer, _ = document_agent.run("qa","Вычисли среднее время A и B в Python. Укажи источник.",[doc],[],t,5)
    assert "15" in answer and "[1]" in answer and len(t.steps["plan-2"]["finding"]) <= 280
    assert [e["python_phase"] for e in events if e["id"]=="tool-2"] == ["inputs","running","error"]
    repaired = next(s for s in t.steps.values() if s.get("retry_of")=="tool-2" and s.get("analysis"))
    assert [e["python_phase"] for e in events if e["id"]==repaired["id"]] == ["inputs","running","done"]
    assert list(map(Decimal,repaired["analysis"]["values"])) == [15]
    assert repaired["analysis"]["cells"][-1]["name"] == "result"
    assert repaired["analysis"]["cells"][-1]["values"] == repaired["analysis"]["values"]
    print("Live model repair" if live_repair else "Fixed planner replay", repaired["code"], answer, flush=True)

if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--live-repair", action="store_true", help="Use the configured model after the injected worker error.")
    check(args.parse_args().live_repair)
