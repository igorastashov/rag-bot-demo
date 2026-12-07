"""Check a failed numerical program and its correction using the real offline IPC worker."""
import argparse
import json
from contextlib import nullcontext
from decimal import Decimal
from itertools import count
from types import SimpleNamespace
from unittest.mock import patch

from app import document_agent, llm_client
from app.analysis_client import analyze
from app.agent_tools import Calculate, PythonAnalysis, Verdict, calculate, choice_schema
from app.retrieval import Trace


def check(live_repair=False):
    data = {"text":"Jan 9. Feb 15. Mar 25. Apr 18."}
    samples = [dict(ref="S1",quote=f"{label} {number}",value=str(number),label=label)
               for label,number in [("Jan",9),("Feb",15),("Mar",25),("Apr",18)]]
    args = dict(points=samples, title="Изменения", unit="ед.",chart="bar",result_labels=["I","II"])
    def run_python(code, **changes):
        return analyze(PythonAnalysis(**{**args,**changes,"code":code}),[data],{},"")
    failed = [
        ("result = {v: v for v in values}", {}, "DictComp"),
        ("result = values[7]", {}, "Строка 1"),
        ("result = values[", {}, "позиция"),
        ("result = sum(values)", {}, "подпис"),
        ("result = sum(values)", {"result_labels":[]}, "result_labels"),
    ]
    for code,changes,error in failed:
        try:
            run_python(code,**changes)
        except ValueError as exc:
            assert error in str(exc), exc
        else:
            raise AssertionError(code)
    graph = run_python("result = [values[1]-values[0], values[3]-values[2]]")
    assert graph["values"] == ["6","-7"] and graph["labels"]==["I","II"] and graph["png"]
    assert (graph["chart_values"],graph["chart_labels"],graph["chart_unit"]) == (graph["values"],graph["labels"],"ед.")
    volumes = dict(text="I: 12 л. II: 19 л. III: 15 л. IV: 21 л.")
    periods = [("I","12"),("II","19"),("III","15"),("IV","21")]
    series_points = [dict(ref="S1",label=p,quote=f"{p}: {v} л",value=v) for p,v in periods]
    request = PythonAnalysis(points=series_points, title="Замеры по периодам", unit="%", chart="line",
                             chart_unit="л", result_labels=["Изменение"],
                             code="chart_values = values\nresult = (values[-1]-values[0])/values[0]*100")
    plotted = analyze(request,[volumes],{},"Покажи ряд измерений и рост в процентах.")
    assert plotted["values"] == ["75.00"] and plotted["unit"]=="%" and plotted["png"]
    assert plotted["chart_values"] == [v for _,v in periods] and plotted["chart_unit"] == "л"
    assert plotted["chart_labels"] == [label for label,_ in periods] and plotted["labels"] == ["Изменение"]
    # Absolute changes and relative changes give different leaders. Two relative
    # changes tie; the first station must supply the companion measurement.
    stations = [("Север",5,6,213), ("Восток",10,15,117), ("Центр",20,30,505), ("Запад",8,4,99)]
    measurements = [(f"{station} {label}", values[col]) for col,label in
                    enumerate(("исходный уровень","конечный уровень","резерв")) for station,*values in stations]
    samples = [dict(ref="S1",label=label,quote=f"{label} {number}",value=str(number))
               for label,number in measurements]
    code = ("base = values[:4]\nlast = values[4:8]\nreserve = values[8:]\n"
            "changes = [last[0]/base[0]-1,last[1]/base[1]-1,last[2]/base[2]-1,last[3]/base[3]-1]\n"
            "leader = argmax(changes)\nlowest = argmin(changes)\n"
            "result = [leader,reserve[leader],lowest,reserve[lowest]]")
    paired = PythonAnalysis(points=samples, code=code, unit="", chart="none", title="Сравнить замеры")
    answers = analyze(paired,[{"text":"\n".join(p["quote"] for p in samples)}],{},"Сопоставь относительное изменение и резерв.")
    assert answers["values"] == ["1","117","3","99"]
    # Reverse the ordering rule to exercise the last branch for the minimum
    # and the middle branch for the first tied maximum, using the same evidence.
    prefix = code[:code.index("result = ")]
    for name,expected in [("leader","117"),("lowest","99")]:
        choose = (f"if {name} == 0:\n    picked = reserve[0]\n"
                  f"elif {name} == 1:\n    picked = reserve[1]\n"
                  f"elif {name} == 2:\n    picked = reserve[2]\n"
                  "else:\n    picked = reserve[3]\nresult = picked")
        branch = paired.model_copy(update={"code":prefix+choose})
        record = analyze(branch,[{"text":"\n".join(p["quote"] for p in samples)}],{},"Сопоставь изменения.")
        assert record["values"] == [expected]
        assert [c["values"] for c in record["cells"] if c["name"]=="picked"] == [[expected]]
    series = run_python("result = 0\nfor x in values:\n    result += x",chart="none",result_labels=[])
    assert series["values"] == ["67"] and series["cells"][-1]["values"] == ["67"]
    assert run_python("result = sum(v / 2 for v in values)",chart="none",result_labels=[])["values"]==["33.5"]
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
    for prefix in ("", "reading_after_calibration = mean(values)  # engineering measurement\n"*23):
        long_code = prefix+"result = mean(values)"
        payload["function"]["code"] = long_code
        left, right = json.dumps(payload).rsplit("mean(values)",1)
        chunks = [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=piece),finish_reason=reason)])
                  for piece,reason in [(left,None),("mean(values)"+right,None),("","stop")]]
        drafts = []
        with patch.object(llm_client, "_client") as client, patch.object(llm_client, "monotonic", side_effect=count(1)):
            client.with_options.return_value.chat.completions.create.return_value = nullcontext(iter(chunks))
            parsed = llm_client.structured([],schema,on_code=drafts.append)
        assert drafts == [prefix+"result = ", long_code] and parsed.function.code == long_code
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
