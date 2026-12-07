"""Verify citation provenance independently of model output."""
from types import SimpleNamespace

from app.citations import stated_facts, verify
from app.citation_repair import QuoteSelection,repair
from app.calculation_evidence import link_results, result_quotes
from app.agent_tools import Calculate, Fact, calculate


def check():
    text = "Значение в архиве −68,75 мм.\nШлюз K-9\nоткрыли во вторник. Партия 12 756 деталей."
    sources = [{"document_id": "archive", "text": text},
               {"document_id": "scan", "kind": "page", "page": 2, "layout": "Код K/9", "table":"Позиция | 80",
                "visual": "Событие пришлось на среду.", "text": "Событие пришлось на среду. Код K/9"}]
    aliases = {"archive":"D1", "scan":"D2"}
    def cite(n, alias, quote):
        return SimpleNamespace(source=n, doc_id=alias, quote=quote)
    quotes = verify([cite(1,"D1","шлюз K-9 открыли во вторник"),cite(2,"D2","Код K/9")], [1,2], sources, aliases)
    assert text[quotes[0]["start"]:quotes[0]["stop"]] == quotes[0]["quote"] == "Шлюз K-9\nоткрыли во вторник"
    assert quotes[1]["field"] == "layout"
    located = verify([cite(2,"D2","Позиция | 80"), cite(2,"D2","Код K/9")], [2], sources, aliases)
    assert [q["field"] for q in located] == ["table","layout"]
    def choose(*args,**kwargs):
        return QuoteSelection(passages=[dict(source=2,field="table",first=1,last=1)])
    confirmed = cite(1,"D1","Шлюз K-9")
    invalid = cite(2,"D2","Отсутствующая строка")
    try:
        repair("Шлюз [1][2].",[1,2],[confirmed,invalid],sources,aliases,"?",None)
    except ValueError:
        pass
    else:
        raise AssertionError("A claim silently lost one of its cited documents.")
    amended,links,_,quotes=repair("Шлюз [1]. Позиция [2].",[1,2],[confirmed,invalid],sources,aliases,"?",choose)
    assert links==[1,2] and quotes[-1]["field"]=="table" and quotes[-1]["quote"]=="Позиция | 80"
    try:
        repair("Позиция [2].",[2],[invalid],sources,aliases,"?",lambda *a,**kw:QuoteSelection(passages=[]))
    except ValueError:
        pass
    else:
        raise AssertionError("A claim lost its only reference.")
    # Only an inline reference can contribute evidence. A spare citation, real or
    # invented, cannot block a grounded answer or supply a missing linked quote.
    extras = [cite(2,"D2","Код K/9"), cite(19,"D1","непроверенный источник")]
    assert verify([cite(1,"D1","Шлюз K-9"), *extras], [1], sources, aliases) == [
        {"source":1, "doc_id":"archive", "page":None, "quote":"Шлюз K-9",
         "field":"text", "start":text.index("Шлюз"), "stop":text.index("Шлюз")+len("Шлюз K-9")}]
    for entries, ids in [([], [1]), ([cite(1,"D2","Шлюз K-9")],[1]), ([cite(1,"D1","68,75")],[1]),
                         (extras, [1]), ([cite(1,"D1","выдумано"), *extras], [1]), (extras, [0]), (extras, [19]),
                         ([cite(1,"D1","−68")],[1]), ([cite(1,"D1","756 деталей")],[1]),
                         ([cite(1,"D1","Партия 12")],[1]), ([cite(2,"D2","Код K-9")],[2]),
                         ([cite(2,"D2","Событие пришлось на среду.")],[2]), ([cite(1,"D1","  ")],[1])]:
        try:
            verify(entries, ids, sources, aliases)
        except ValueError:
            continue
        raise AssertionError(entries)
    print("Verified quote coverage, original offsets, signs, source identity and visual provenance")


def check_calculations():
    docs = [{"document_id":"west","page":4,"text":"Портовый пост.\nПрилив А: 18 см.\nМетка осадкомера: 18 см."},
            {"document_id":"east","page":7,"kind":"page","layout":"Каменный пост.\nПрилив Б: 5 см.","text":"описание"},
            {"document_id":"other","page":2,"text":"Задержка: 21 с.\nМетка осадкомера: 18 см."}]
    aliases = {"west":"D1","east":"D2","other":"D3"}
    def op(ref, value, quote):
        return dict(ref=ref, value=value, quote=quote)
    cs = {}
    def run(key, operation, left, right, unit):
        cs[key] = calculate(Calculate(operation=operation,left=left,right=right,unit=unit),
                            docs,cs,"Умножь разницу на 2.")
    run("C1","subtract",op("S1","18","Прилив А: 18 см."),op("S2","5","Прилив Б: 5 см."),"см")
    run("C2","multiply",op("C1","13","13"),op("Q","2","на 2"),"см")
    run("C3","subtract",op("S3","21","Задержка: 21 с."),op("S1","18","Метка осадкомера: 18 см."),"с")
    text = "Удвоенная разница 26 см [C2]."
    answer,proof,used,_ = link_results(text,[],docs,cs,[])
    assert answer == "Удвоенная разница 26 см [1][2]."
    assert set(used) == {"C1","C2"}
    assert [(p["source"],p["quote"],p["field"]) for p in proof] == [
        (1,"Прилив А: 18 см.","text"), (2,"Прилив Б: 5 см.","layout")]
    assert verify([], [1,2], docs, aliases, operand_quotes=proof) == proof
    assert result_quotes("C2",docs,cs,[]) == proof
    heading = "Портовый пост."
    with_header = {**cs, "C1":{**cs["C1"], "operands":[{**cs["C1"]["operands"][0],
        "column_quote":{"quote":heading,"field":"text","start":0,"stop":len(heading)}},cs["C1"]["operands"][1]]}}
    assert [q["quote"] for q in result_quotes("C1",docs,with_header,[])] == [
        "Прилив А: 18 см.",heading,"Прилив Б: 5 см."]
    for q in proof:
        assert docs[q["source"]-1][q["field"]][q["start"]:q["stop"]] == q["quote"]
    duplicate = type("Citation",(),dict(source=1,doc_id="D3",quote="Метка осадкомера: 18 см."))()
    try:
        repair("Метка [1].",[1],[duplicate],docs,aliases,"?",None)
    except ValueError:
        pass
    else:
        raise AssertionError("Ambiguous quotation was assigned to a different document.")
    mistyped = type("Citation",(),dict(source=2,doc_id="D1",quote="Прилив Б: 5 см."))()
    *_, checked = repair("Прилив [2].", [2],[mistyped],docs,aliases,"?",None)
    assert checked[0]["doc_id"] == "east" and checked[0]["source"] == 2
    numeric_alias = type("Citation",(),dict(source=2,doc_id="D1",quote="5"))()
    *_, checked = repair(answer,[1,2],[numeric_alias],docs,aliases,"?",None,operand_quotes=proof)
    assert checked[-1]["doc_id"] == "east"
    # Legacy numeric drafts must still attach the other original input.
    amended, evidence, chosen,_ = link_results("Разница 13 см [2].",[],docs,cs,[])
    assert "[1]" in amended and len(evidence) == 2 and list(chosen) == ["C1"]
    # A same-valued number in a different document cannot pull in a trial's sources.
    foreign = "Время отклика 13 с [3]."
    assert link_results(foreign, [], docs, cs, []) == (foreign,[],{},[])
    result = {"values":["26.49"],"operands":[op("C2","26","26")],"png":None}
    _, ps, chosen, included = link_results("Итог 26,5 [P1].",[],docs,cs,[result])
    assert [q["source"] for q in ps] == [1,2] and set(chosen) == {"C1","C2"} and included == [result]
    for broken in ("Время 13. Длина 999 [C1].","Длина 26 [C9].","Длина 25 [C2]."):
        try:
            link_results(broken,[],docs,cs,[])
        except ValueError:
            continue
        raise AssertionError(broken)
    # A proof with forged coordinates, field, document, or a token suffix fails closed.
    location=cs["C1"]["operands"][0]
    s=docs[0]["text"].index("18")
    for change in (dict(doc_id="east"),dict(field="visual"),dict(start=0),dict(value="8",start=s+1,stop=s+2,quote="8")):
        tampered={"C1":{**cs["C1"],"operands":[{**location, **change},cs["C1"]["operands"][1]]}}
        try:
            link_results("Разница 13 [C1].",[],docs,tampered,[])
        except ValueError:
            continue
        raise AssertionError(change)
    declared = [Fact(subject="Прилив",relation="превышает",object="отметку",source=1),
                Fact(subject="Прилив",relation="закрыл",object="порт",source=1),
                Fact(subject="Прилив",relation="превышает",object="отмет",source=1),
                Fact(subject="Прилив",relation="превышает",object="1",source=1),
                Fact(subject="Прилив",relation="превышает",object="отметку",source=2)]
    assert stated_facts(declared,"Прилив превышает отметку [1]. Закрыто на ремонт [2].") == [declared[0].model_dump()]
    print("Verified chained and Python calculations, scoped sources, displayed precision and adversarial substitutions")


def check_finish_registry():
    import json
    from unittest.mock import patch
    from app import document_agent
    from app.agent_tools import Verdict
    from app.retrieval import Trace

    documents = [SimpleNamespace(id=k, name=k+".txt", pages=None) for k in ("west","east","annex")]
    data = ["Верхний пост: 81 затвор.", "Нижний пост: 17 затворов.", "Монтажный объём: 64 литра."]
    hits = [(dict(document_id=doc.id, name=doc.name, chunk_index=0, page=None), body)
            for doc, body in zip(documents, data)]
    actions = iter([("search",dict(query="Описи двух постов")),
                    ("calculate",dict(operation="subtract",unit="затвора",
                        left=dict(ref="S1",value="81",quote=data[0]),right=dict(ref="S2",value="17",quote=data[1]))),
                    ("finish",dict(answer="На верхнем посту на 64 затвора больше [C1].",
                                   confidence="high",facts=[],citations=[]))])
    def decide(messages,schema,**kwargs):
        if schema is Verdict:
            checks=json.loads(messages[-1]["content"])
            assert [(s["ref"],s["doc_alias"],s["doc_id"]) for s in checks["источники"]] == [
                ("S1","D1","west"),("S2","D2","east")]
            assert list(checks["расчёты"]) == ["C1"]
            assert [q["quote"] for q in checks["проверенные цитаты"]] == data[:2]
            return Verdict(decision="ok",finding="Сверены две описи")
        kind,args=next(actions)
        return schema.model_validate(dict(goal="Сравнить описи.",requirements=["computation"],
            review="initial" if kind=="search" else "ok",change="continue",finding="",
            remaining=[dict(task="Сверить описи.",tool=kind)],function=dict(tool_name_discriminator=kind,**args)))
    trace=Trace(lambda _:None)
    with patch.object(document_agent,"structured",decide), patch.object(document_agent,"retrieve", return_value=hits):
        answer,sources=document_agent.run("qa","На сколько отличается количество затворов?",documents,[],trace,5)
    assert "[1][2]" in answer and [s.get("anchors") for s in sources] == [[data[0]],[data[1]],None]
    assert [q["doc_id"] for q in trace.steps["tool-3"]["checked_quotes"]] == ["west","east"]
    print("Verified normal Finish registration and persisted marks across two documents with an equal-number decoy")


if __name__ == "__main__":
    check()
    check_calculations()
    check_finish_registry()
