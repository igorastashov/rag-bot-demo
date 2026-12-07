"""Replay a wrong chart measurement from the adjacent panel of an observatory log."""
from types import SimpleNamespace
from unittest.mock import patch

from app import document_agent
from app.agent_tools import ChartVerdict, _operand
from app.calculation_evidence import link_results
from app.retrieval import Trace


def replay(wrong_input, legacy=False):
    doc = SimpleNamespace(id="fieldlog", name="Журнал наблюдений.pdf", pages=9)
    winter = "Зимний маршрут — 7 наблюдений."
    summer = "Летний маршрут — 23 наблюдения."
    body = winter + "\n" + summer
    hit = (dict(document_id=doc.id, name=doc.name, page=6, chunk_index=4),body)
    original = dict(kind="page", page=6, region="full", visual=body, layout=body, text=body, reading_method="слой")
    question = "Покажи на столбчатой диаграмме число наблюдений летнего маршрута."
    actions = ["search","python","finish","stale","fixed","finish"] if wrong_input else ["search","python","finish","fixed","finish"]
    actions = iter(a for a in actions if not legacy or a!="stale")
    review_count = 0
    rendered = []
    clock = [0]
    def emit(event):
        if legacy and event["id"]=="tool-3" and event.get("outcome")=="error":
            clock[0] = 500

    def choose(messages, schema, **kwargs):
        nonlocal review_count
        if schema is ChartVerdict:
            review_count += 1
            if review_count == 1:
                return schema(correction="Проверьте сезон маршрута." if wrong_input else "Исправьте подпись графика.",
                              chart_matches_question=False,source_to_recheck=1 if wrong_input else None)
            return schema(correction=None,chart_matches_question=True,source_to_recheck=None)
        action = next(actions)
        if action == "search":
            tool,args = "search",dict(query="Летний маршрут")
        elif action == "finish":
            ref = len(rendered)
            tool,args = "finish",dict(answer=f"На графике {rendered[-1]} наблюдений [P{ref}].",
                                      facts=[],citations=[],confidence="high")
        else:
            fixed = action=="fixed"
            ref = "S2" if wrong_input and action in {"stale","fixed"} else "S1"
            value, quote = ("23",summer) if fixed or not wrong_input else ("7",winter)
            title = {"python":"Наблюдения", "stale":"За лето", "fixed":"Число летних наблюдений"}[action]
            tool,args = "python_analysis",dict(points=[dict(ref=ref,label="лето",value=value,quote=quote)],
                code="result = values", title=title,unit="наблюдения",chart="bar")
        return schema.model_validate(dict(goal=question,requirements=["plot"],review="ok",change="continue",finding="",
            remaining=[dict(tool=tool,task=question)],function=dict(tool_name_discriminator=tool,**args)))

    def render(action,sources,calculations,question,on_execute):
        value, proof = _operand(action.points[0],sources,calculations,question)
        rows = [{**proof, "sources":[int(proof["ref"][1:])], "label":"лето"}]
        on_execute(rows)
        rendered.append(str(value))
        return dict(code=action.code,operands=rows,values=[str(value)],chart="bar",png="synthetic",
                    chart_values=[str(value)],chart_labels=["лето"],chart_unit=action.unit,unit=action.unit,title=action.title)

    with patch.object(document_agent,"structured",side_effect=choose), \
         patch.object(document_agent,"monotonic",side_effect=lambda:clock[0]), \
         patch.object(document_agent,"retrieve",return_value=[hit]), \
         patch.object(document_agent,"expand_pages",side_effect=lambda sid,hits:hits), \
         patch.object(document_agent,"outline",return_value=(None,{})), \
         patch.object(document_agent,"native_layout",return_value=""), \
         patch.object(document_agent,"summarize_searches",return_value=[dict(query=question,цитаты=[])]), \
         patch.object(document_agent,"inspect_page",return_value=original) as inspect, \
         patch.object(document_agent.analysis_client,"available",return_value=True), \
         patch.object(document_agent.analysis_client,"analyze",side_effect=render):
        trace = Trace(emit)
        answer,sources = document_agent.run("qa",question,[doc],[],trace,5)
        if legacy:
            saved = trace.checkpoint
            last = saved["observations"][-1]
            del last["recheck_source"]
            last.update(error="Исправьте график в Python: "+last["error"], needs_evidence=False)
            del saved["analyses"][0]["recheck_source"]
            clock[0] = 0
            trace = Trace(lambda event:None)
            answer,sources = document_agent.run("qa","Продолжай.",[doc],[],trace,5,resume=saved)
    assert review_count == 2 and "23 наблюдений" in answer, [(s["id"],s["detail"]) for s in trace.steps.values()]
    if legacy:
        assert trace.steps["tool-1"]["action"]=="read_page" and inspect.call_count==1 and rendered==["7","23"]
        print("Legacy continuation rechecked the disputed page before calculating.")
        return
    assert trace.steps["tool-3"]["outcome"]=="error"
    prior = trace.steps["tool-2"]["analysis"]
    if wrong_input:
        assert inspect.call_count==1 and inspect.call_args.args[1:4] == (doc.id,6,"full")
        assert trace.steps["tool-4"]["action"] == "read_page"
        assert trace.steps["tool-5"]["outcome"]=="error" and "уже отклонён" in trace.steps["tool-5"]["detail"]
        assert rendered==["7","23"]
        try:
            link_results("7 [P1]",[],sources,{},[prior])
        except ValueError as exc:
            assert "отклонены" in str(exc)
        else:
            raise AssertionError("Old chart reattached as a final source")
    else:
        assert not inspect.called and rendered==["23","23"]
    print("Input discrepancy: inspected original, refused identical evidence, accepted new row." if wrong_input else
          "Presentation discrepancy: same measured value could be replotted without a new document lookup.")


if __name__ == "__main__":
    replay(True)
    replay(False)
    replay(True,legacy=True)
