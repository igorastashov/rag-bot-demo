"""Replay a failed Python input, then repair it in the same one-page source."""
from types import SimpleNamespace
from unittest.mock import patch

from app import document_agent
from app.agent_tools import Verdict, _operand
from app.retrieval import Trace


def check():
    doc = SimpleNamespace(id="stock", name="Опись жетонов.txt", pages=None)
    left, right = "Верхняя касса: 31 жетон.", "Нижняя касса: 9 жетонов."
    hit = (dict(document_id=doc.id, name=doc.name, chunk_index=0, page=None), left+"\n"+right)
    def task(first):
        return dict(points=[dict(label="верх",**first),dict(label="низ",ref="S1",value="9",quote=right)],
                    code="result = values[0] - values[1]",title="Разница остатков",unit="жетона",chart="none")
    registered = task(dict(ref="S1.1"))
    corrected = task(dict(ref="S1",value="31",quote=left))
    initial = [("search",dict(query="Кассы")),("python_analysis",registered),("python_analysis",registered)]
    resumed = [("python_analysis",registered),("python_analysis",corrected),
               ("search",dict(query="Верхняя касса", targets=[dict(document="D1",query="Номер из описи")])),
               ("python_analysis",registered),("finish",dict(answer="Разница 22 жетона [P2].",
                   facts=[],citations=[],confidence="high"))]
    clock = [0]
    invocations = []
    phase = initial
    seq = iter(phase)
    def choose(messages,schema,**kwargs):
        if schema is Verdict:
            return Verdict(decision="ok",finding="Проверены обе строки описи.")
        name, args = next(seq)
        if phase is resumed and name=="python_analysis":
            assert "PythonAnalysis" in str(schema.model_json_schema()["properties"]["function"])
        return schema.model_validate(dict(goal="Сравнить остатки.",requirements=["computation"],
            review="ok",change="continue",finding="",remaining=[dict(tool=name,task="Сверить опись.")],
            function=dict(tool_name_discriminator=name,**args)))
    def analyze(action,sources,calculations,question,on_execute):
        invocations.append(action.points[0].ref)
        values, proofs = zip(*[_operand(p,sources,calculations,question) for p in action.points])
        rows = [{**p,"sources":[1]} for p in proofs]
        on_execute(rows)
        return dict(code=action.code,operands=rows,values=[str(values[0]-values[1])],
                    chart=action.chart,unit=action.unit,title=action.title)
    def register(groups,sources,*args,**kwargs):
        assert len(sources) == 1
        sources[0]["verified_inputs"] = [dict(value="31",quote=left,label="остаток")]
        return [{"query":groups[0][1],"цитаты":[{"ref":"S1","input_ref":"S1.1","value":"31","цитата":left}]}]
    def emit(step):
        if phase is initial and step["id"]=="tool-3" and step.get("outcome")=="error":
            clock[0] += 500
    with patch.object(document_agent,"monotonic",side_effect=lambda:clock[0]), \
         patch.object(document_agent,"structured",side_effect=choose), \
         patch.object(document_agent,"retrieve",return_value=[hit]), \
         patch.object(document_agent,"summarize_searches",side_effect=register), \
         patch.object(document_agent.analysis_client,"available",return_value=True), \
         patch.object(document_agent.analysis_client,"analyze",side_effect=analyze):
        trace=Trace(emit)
        document_agent.run("qa","Вычисли разницу в Python.",[doc],[],trace,5)
        assert invocations == ["S1.1"]
        snapshot=trace.checkpoint
        assert len(snapshot["sources"]) == 1
        # A saved checkpoint from a release that locked both numeric tools.
        snapshot["operand_failures"] = [[1,"calculate",2],[1,"python_analysis",2]]
        phase=resumed
        seq=iter(phase)
        trace=Trace(emit)
        answer,sources=document_agent.run("qa","Продолжай.",[doc],[],trace,5,resume=snapshot)
    assert invocations == ["S1.1","S1","S1.1"], invocations
    assert trace.steps["tool-1"]["outcome"]=="error" and trace.steps["tool-2"]["python_phase"]=="done"
    assert trace.steps["tool-3"].get("outcome") != "error"
    assert trace.steps["tool-4"]["python_phase"]=="done"
    assert len(sources)==1 and answer=="Разница 22 жетона [1]."
    print("Identical failed call skipped across resume; corrected input and later registered slot both execute on the original page.")


if __name__=="__main__":
    check()
