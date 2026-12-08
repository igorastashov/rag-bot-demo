"""Replay a verifier correction using the production agent loop and strict schemas."""
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from httpx import ConnectError, ReadTimeout
from pydantic import ValidationError

from app import document_agent, passages, rag_pipeline
from app.agent_tools import ArithmeticVerdict, ChartVerdict, Finish, MissingOperand, Operand, Search, Verdict, _operand, choice_schema
from app.retrieval import Trace


def check():
    doc = SimpleNamespace(id="test", name="Ведомость.txt", pages=None)
    trace = Trace(lambda _: None)
    question = "Каков оборот в ноябре?"
    decisions = [
        ("initial", "initial", "", "search", {"query": "оборот ноября"}),
        ("ok", "continue", "Строка ноября найдена.", "finish", {"answer":"Оборот 90 рублей [1]."}),
    ]
    corrections = iter(["В строке ноября 60 рублей, а 90 относится к октябрю.", None])
    sequence = iter(decisions)

    def route(messages, schema, **kwargs):
        if schema is Verdict:
            return Verdict(correction=next(corrections))
        if schema is document_agent.LookupDraft:
            payload = json.loads(messages[-1]["content"])
            assert payload["замечание к прошлому ответу"].startswith("В строке ноября 60")
            assert payload["строки источников"]["1/text"].endswith("2. Ноябрь 60 рублей.")
            return schema(answer="Оборот 60 рублей.", passages=[dict(source=1, field="text", first=2, last=2)])
        verdict, change, finding, tool, args = next(sequence)
        if tool == "finish":
            args.update(facts=[], confidence="high", citations=[{"doc_id":"D1","source":1,"quote":"Ноябрь 60 рублей"}])
        return schema.model_validate({"goal":"Найти оборот за ноябрь", "review":verdict,
            "finding":finding,"change":change,"remaining":[{"task":"Проверить ведомость","tool":tool}],
            "function":{"tool_name_discriminator":tool,**args}})

    hit = ({"document_id":"test", "name":doc.name,"page":None,"chunk_index":0},"Октябрь 90 рублей.\nНоябрь 60 рублей.")
    with patch.object(document_agent, "structured", route), patch.object(document_agent, "retrieve", return_value=[hit]) as search:
        answer, sources = document_agent.run("test",question,[doc],[],trace,5)
    search.assert_called_once()
    assert answer == "Оборот 60 рублей. [1]" and len(sources) == 1
    assert trace.steps["tool-2"]["outcome"] == "error"
    assert trace.steps["plan-3"]["change"] == "shorten" and trace.steps["plan-3"]["reviews"] == "tool-2"
    assert trace.steps["tool-3"]["verdict"] == "ok"
    print("A focused revision uses existing evidence and goes through the same verifier")


def check_verification_contract():
    legacy = {"decision":"ok", "finding":"Ответ содержит фактические ошибки."}
    for schema, extras in [(Verdict,{}), (ArithmeticVerdict,{"reports_calculated_value":False}),
                           (ChartVerdict,{"chart_matches_question":True,"source_to_recheck":None})]:
        assert schema.model_validate({**extras,"correction":None}).correction is None
        for invalid in [legacy, {**legacy,"correction":None}, {"correction":"  "}, {}]:
            try:
                schema.model_validate({**extras,**invalid})
            except ValidationError:
                pass
            else:
                raise AssertionError("Ambiguous or missing review accepted")

    doc = SimpleNamespace(id="hatch", name="Реестр люков.txt", pages=None)
    excerpt = "Люк Н расположен в западной галерее."
    hit = (dict(document_id=doc.id, name=doc.name, page=None, chunk_index=0), excerpt)
    for reviewed, label, expected in [
        (legacy, "южной", "partial"),
        ({"correction":"The quoted location is west, not south."}, "южной", "partial"),
        ({"correction":None}, "западной", "verified")
    ]:
        clock = [0]
        answer = f"Люк Н в {label} галерее [1]."
        actions = iter([dict(tool_name_discriminator="search",query="Люк Н"),
                        dict(tool_name_discriminator="finish",answer=answer,facts=[],confidence="high",
                             citations=[dict(doc_id="D1",source=1,quote=excerpt)])])
        def choose(messages, schema, **kwargs):
            if schema is Verdict:
                return schema.model_validate(reviewed)
            action = next(actions)
            return schema.model_validate(dict(goal="Установить место.",review="ok",change="continue",finding="",
                remaining=[dict(tool=action["tool_name_discriminator"],task="Сверить реестр.")],function=action))
        def emit(step):
            if step["id"] == "tool-2" and step.get("outcome") == "error":
                clock[0] = 500
        with patch.object(document_agent, "monotonic", side_effect=lambda:clock[0]), \
             patch.object(document_agent, "structured", side_effect=choose), \
             patch.object(document_agent, "retrieve", return_value=[hit]), \
             patch.object(rag_pipeline, "list_documents", return_value=[doc]):
            reply, _ = rag_pipeline.prepare_answer("test","Где расположен люк Н?",[], emit=emit)
        finish = next(s for s in reply.trace if s.get("action") == "finish")
        assert reply.trace[-1]["outcome"] == expected
        if expected == "verified":
            assert finish["verdict"] == "ok" and finish["answer_kind"] == "answer"
            assert len(reply.citations) == 1 and reply.content == answer.replace("[1]","[1](#source-1)")
        else:
            assert finish["outcome"] == "error" and finish.get("verdict") != "ok"
            assert "южной" not in reply.content and not reply.citations
    print("Contradictory reviews and explicit corrections never publish the draft; accepted evidence is delivered.")


def check_plan_scope(compact=False, scoped=False):
    supported = ("search", "calculate", "finish")
    initial = choice_schema((Search,), supported)
    decision = dict(goal="Проверить запись", review="initial", change="initial", finding="",
                    function=dict(tool_name_discriminator="search", query="объём"))
    for invalid in [("calculate",), ("search","read_page"), ("search","python_analysis"), ("search","finish","search")]:
        try:
            initial.model_validate({**decision, "remaining":[dict(task="Шаг", tool=t) for t in invalid]})
        except ValidationError:
            continue
        raise AssertionError(f"Invalid proposed route accepted: {invalid}")
    initial.model_validate({**decision,"remaining":[dict(task="Шаг", tool=t) for t in supported]})

    doc = SimpleNamespace(id="site", name="Объекты.pdf", pages=7)
    body = "Таблица. Павильон «Лира». Места в зале: 42."
    if scoped:
        body = body.replace(". Места", ".\nМеста")
    goal = "Назвать вместимость зала"
    trace = Trace(lambda _: None)
    def route(messages,schema,**kwargs):
        payload = json.loads(messages[-1]["content"])
        if schema is Verdict:
            if scoped:
                assert "текст" not in payload["источники"][0]
                assert payload["проверенные цитаты"][0]["quote"] == "Места в зале: 42."
            else:
                assert payload["источники"][0]["текст"] == body
            if compact:
                assert payload["ответ"] == "42 места [1]"
            return Verdict(correction=None)
        if schema is document_agent.LookupDraft:
            assert scoped and payload["страницы источников"] == {"1": 3}
            assert payload["строки источников"]["1/layout"].splitlines()[1] == "2. Места в зале: 42."
            return schema(answer="42 места.", passages=[dict(source=1,field="layout",first=2,last=2)])
        if not payload["результаты инструментов"]:
            assert body not in str(messages)
            assert payload["документы"] == {"D1":{"файл":doc.name,"страниц":7}}
            assert payload["инструменты для планирования"] == ["search","read_page","compare_columns","calculate","finish"]
            args = dict(tool_name_discriminator="search",query="вместимость павильон")
            if scoped:
                args.update(targets=[{"document":"D1", "query":"число мест павильона"}],
                            formulations={"queries":["вместимость зала"], "terms":["места"]})
        else:
            args = dict(tool_name_discriminator="finish",answer="42 места [1].",facts=[],confidence="high",citations=[dict(source=1,doc_id="D1",quote="Места в зале: 42")])
            if compact:
                args.update(answer="42 места [1]. В журнале есть также запись предыдущей проверки.",
                            single_value={"value":"42","unit":"места"})
        return schema.model_validate(dict(goal=goal,review="ok",change="continue",finding="",one_number_requested=compact,
            remaining=[dict(task=goal,tool=args["tool_name_discriminator"])],function=args))
    hit = (dict(document_id=doc.id,name=doc.name,page=3,chunk_index=0),body)
    with patch.object(document_agent,"structured",route), patch.object(document_agent,"retrieve",return_value=[hit]) as search, \
         patch.object(document_agent,"outline",return_value=({},{})), patch.object(document_agent,"inspect_page") as inspect, \
         patch.object(document_agent,"native_layout",return_value=body), \
         patch.object(document_agent,"summarize_searches") as reread, \
         patch.object(document_agent.analysis_client,"available",return_value=False):
        question = "Сколько мест в зале павильона «Лира» согласно таблице?"
        answer, _ = document_agent.run("test",question + (" Верни только число с единицей." if compact else ""),[doc],[],trace,5)
        inspect.assert_not_called()
        reread.assert_not_called()
        if scoped:
            assert search.call_args.args[1:4] == ("число мест павильона", [], {doc.id:doc.name})
            assert search.call_args.kwargs["expansion"]["queries"] == ["вместимость зала"]
    assert answer == ("42 места. [1]" if scoped else "42 места [1]" if compact else "42 места [1].")
    assert trace.steps["tool-2"]["checked_sources"] == [1]
    assert trace.steps["plan-1"]["documents"] == [{"файл":doc.name,"страниц":7}]
    assert "tool_catalog" not in trace.steps["plan-2"]
    print("Planner scope has only catalog and supported tools; unambiguous labeled row verified without extra page read")


def check_unlisted_condition():
    check = document_agent._check_unlisted
    question = "Порог для серии 82 при температуре 4,5 градуса?"
    good = [{"field":"table", "quote":"82 | 4,25 | 31\n82 | 4,75 | 37"}]
    assert check("4.5", question, good)
    assert not check("4.5", question, [{"field":"table", "quote":"82 | 4,5 | 34"}])
    assert not check("4.5", question, [{"field":"table", "quote":"81 | 4,25 | 82"}])
    assert not check("4.5", question, [{"field":"text", "quote":good[0]["quote"]}])
    assert not check("3.5", question, good)
    assert not check("4.5", question + " Или при 6?", good)


def check_new_evidence():
    doc = SimpleNamespace(id="route", name="Карта.pdf", pages=1)
    draft = dict(answer="Переход занимает 8 минут [1].", facts=[], confidence="high", citations=[dict(source=1,doc_id="D1",quote="Время перехода 8 минут")])
    sequence = iter([("search", dict(query="время перехода")), ("finish", draft),
                     ("read_page", dict(document="D1",page=1,region="full",focus="Проверить подпись")),
                     ("finish", {**draft, "answer":"Переход занимает 8 минут [1] [2].",
                      "citations":draft["citations"] + [dict(source=2,doc_id="D1",quote="Время перехода 8 минут")]})])

    def decide(messages, schema, **kwargs):
        if schema is Verdict:
            evidence = json.loads(messages[-1]["content"])
            assert [s["номер"] for s in evidence["источники"]] == [1, 2]
            return Verdict(correction=None)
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
    drafts = iter(["По средам [99].", "По средам.", "По средам [1]."])
    def decide(messages, schema, **kwargs):
        if schema is Finish:
            return Finish(answer=next(drafts), confidence="high", citations=[dict(source=1,doc_id="D1",quote="Архив открыт по средам")], facts=[])
        if schema is Verdict:
            checks = json.loads(messages[-1]["content"])
            assert [row["номер"] for row in checks["источники"]] == [1]
            return Verdict(correction=None)
        if trace.steps.get("tool-1"):
            raise ReadTimeout("No decision from provider")
        return schema.model_validate(dict(goal=goal, review="initial", change="initial", finding="",
            remaining=[dict(task=goal, tool="search")],
            function=dict(tool_name_discriminator="search", query="день работы архива")))
    with patch.object(document_agent,"structured",decide), patch.object(document_agent,"retrieve",return_value=[hit]):
        answer, _ = document_agent.run("test", "В какой день открыт архив?", [doc], [], trace, 5)
    assert trace.steps["tool-2"]["outcome"] == "error" and "номера" in trace.steps["tool-2"]["detail"]
    assert trace.steps["tool-3"]["outcome"] == "error" and "ссылку" in trace.steps["tool-3"]["detail"]
    assert answer == "По средам [1]." and trace.steps["tool-4"]["verdict"] == "ok"
    print("Drafts with invented or absent citations rejected, corrected draft went through the normal verifier")


def check_disconnected_planner():
    doc = SimpleNamespace(id="manual", name="Manual.txt", pages=None)
    hit = (dict(document_id=doc.id, name=doc.name, page=None, chunk_index=3), "Switch K controls the fan.")
    question = "Which switch controls the fan?"
    for matches, failure, reason, detail in (
        ([hit], ConnectError("offline"), "model_unavailable", "Сервер модели временно недоступен"),
        ([], ConnectError("offline"), "model_unavailable", "Сервер модели временно недоступен"),
        ([hit], ReadTimeout("timed out"), "model_timeout", "Модель не ответила за время ожидания"),
    ):
        trace = Trace(lambda _: None)
        with patch.object(document_agent, "structured", side_effect=failure) as model, \
             patch.object(document_agent, "retrieve", return_value=matches) as search:
            answer, sources = document_agent.run("isolated", question, [doc], [], trace, 5)
        model.assert_called_once()
        search.assert_called_once()
        assert search.call_args.args[:4] == ("isolated", question, [], {doc.id: doc.name})
        assert search.call_args.kwargs == {"local_only": True}
        assert trace.steps["plan-1"]["detail"] == detail and trace.steps["plan-1"]["reason"] == reason
        assert "plan-2" not in trace.steps and trace.steps["tool-1"]["action"] == "search"
        assert detail in answer and "Switch K" not in answer and "[1]" not in answer
        assert len(sources) == len(matches) and ("фрагменты" in answer) == bool(sources)
        if sources:
            assert sources[0]["text"] == hit[1] and sources[0]["view"] == "search"


def check_comparison_evidence():
    from app.agent_tools import CompareColumns, ComparisonSelection
    from app.comparison_answer import ComparisonAnswers
    from app.citations import verify

    sources = []
    def record(ref):
        source = {**ref,"number":len(sources)+1}
        sources.append(source)
        return source
    t = ComparisonAnswers()
    rows = {i:{"quote":f"{label} | {a} | {b}", "delta":str(b-a),
               "values":[str(a),str(b)], "marks":[{"text":label,"boxes":[[0,i/10,.6,i/10+.01]]}]}
            for i,(label,a,b) in enumerate([("A",1,3),("B",2,4),("Printed total",4,7)],1)}
    parent = record({"kind":"page","document_id":"record","page":4,"focus":"comparison","preview":"from → to",
                     "table":"\n".join(row["quote"] for row in rows.values())})
    t.rows[1] = rows
    action = CompareColumns(document="D1",page=4,first="from",second="to")
    selection=ComparisonSelection(direction="keep",endpoint_rows=[],rows=[1,2],total=3,additive=True,covers_question=True)
    assert selection.endpoints(action,rows)==("from","to")
    assert selection.model_copy(update={"direction":"transpose","endpoint_rows":[2,1]}).endpoints(action,rows)==("B","A")
    try:
        CompareColumns(document="D1",page=4,first="Measure",second="measure")
    except ValidationError:
        pass
    else:
        raise AssertionError("A repeated measure is not a pair of endpoints.")
    t.make_section(selection,rows,parent,action,record)
    assert t.ready_marker == "{{S1}}"
    draft = Finish(answer="{{S1}}",facts=[],citations=[],confidence="high")
    final,_ = t.expand(draft)
    linked = {int(n) for n in re.findall(r"\[(\d+)\]",final.answer)}
    assert linked == {1,2,3,4} and "{{S" not in final.answer
    refs, selected = t.resolve(final.citations,linked)
    assert len(verify(refs,linked,sources,{"record":"D1"}))==6
    t.attach_marks(sources,selected)
    assert [s["text"] for s in sources[0]["evidence_marks"]]==["A","B","Printed total"]
    assert [s["text"] for s in sources[1]["evidence_marks"]]==["A"]
    correction = "Нужно проверить направление сравнения."
    assert Verdict(correction=correction).correction == correction
    feedback = correction + " Подробности проверки." * 25
    shown = Verdict(correction=feedback).correction
    assert shown == feedback[:359].rstrip() + "…" and shown.startswith(correction)


def check_truncated_json():
    from httpx import Request, Response
    from openai import APIError, InternalServerError
    from app import llm_client

    limited = InternalServerError("incomplete", response=Response(502,request=Request("POST","http://test/v1")),
                                  body={"error":{"code":"structured_output_failed","message":"finish_reason=length"}})
    verdict = Verdict(correction=None)
    streamed = APIError("structured output was incomplete (finish_reason=length); increase the output budget",
                        Request("POST","http://test/v1"),body=None)
    for failure in (limited,streamed,llm_client.IncompleteStructuredOutput("length")):
        with patch.object(llm_client,"_structured",side_effect=[failure,verdict]) as call:
            assert llm_client.structured([],Verdict,max_tokens=200,timeout=20) == verdict
            assert [c.args[2] for c in call.call_args_list] == [200,528]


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
                ("calculate",delta("S2")), ("finish",dict(answer="Рост составил 4 минуты [2].", facts=[], confidence="high", citations=[dict(source=2,doc_id="D1",quote=original)]))])
    def decide(messages, schema, **kwargs):
        if schema is Verdict:
            return Verdict(correction=None)
        tool, args = next(seq)
        model = schema.model_json_schema()
        if tool == "read_page":
            assert "Calculate" in str(model["properties"]["function"])
            assert "PythonAnalysis" in str(model["properties"]["function"])
        if tool == "calculate":
            assert "Calculate" in str(model["properties"]["function"])
        return schema.model_validate(dict(goal="Сравнить длительности", requirements=["computation"], review="ok",
            change="continue",finding="", remaining=[dict(task="Сверить измерения", tool=tool)],
            function=dict(tool_name_discriminator=tool, **args)))
    trace = Trace(lambda _: None)
    with patch.object(document_agent,"structured",decide), patch.object(document_agent,"retrieve",return_value=[hit]), \
         patch.object(document_agent,"outline",return_value=({},{})), patch.object(document_agent,"inspect_page",return_value=page), \
         patch.object(document_agent.analysis_client,"available",return_value=True):
        answer, _ = document_agent.run("test","На сколько выросло время цикла?",[doc],[],trace,5)
    assert answer == "Рост составил 4 минуты [2]."
    assert trace.steps["tool-3"]["outcome"] == "error" and trace.steps["tool-5"]["calculation"]["value"] == "4"
    assert trace.steps["tool-3"]["operand"] == dict(ref="S1", quote="Март 16 минут", value="16")
    print("A missing operand can be corrected after inspecting the original page")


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
                return Finish(answer="В подвале [1].", confidence="high", citations=[dict(source=1,doc_id="D1",quote="Коробки хранятся в подвале")], facts=[])
            return Verdict(correction=None)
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


def check_uncited_limit():
    doc = SimpleNamespace(id="card", name="Notebook.txt", pages=None)
    body = "Intake temperature: 12 °C."
    question = "What was the 2024 discharge temperature?"
    message = "I could not find a discharge temperature for 2024 in the retrieved text."
    hit = (dict(document_id=doc.id, name=doc.name, page=None, chunk_index=0), body)
    actions = iter([dict(tool_name_discriminator="search", query=question),
                    dict(tool_name_discriminator="finish", answer=message, answer_kind="insufficient_evidence",
                         confidence="low", citations=[], facts=[])])

    def decide(messages, schema, **options):
        if schema is Verdict:
            data = json.loads(messages[-1]["content"])
            assert data["источники"][0]["текст"] == body and not data["проверенные цитаты"]
            return Verdict(correction=None)
        action = next(actions)
        return schema.model_validate(dict(goal=question, review="ok", change="continue", finding="",
            remaining=[dict(task=question, tool=action["tool_name_discriminator"])], function=action))

    trace = Trace(lambda _: None)
    with patch.object(document_agent, "structured", decide), patch.object(document_agent, "retrieve", return_value=[hit]):
        answer, _ = document_agent.run("test", question, [doc], [], trace, 5)
    assert answer == message and trace.steps["tool-2"]["confidence"] == "low"
    assert trace.steps["tool-2"]["answer_kind"] == "insufficient_evidence"
    print("Limitation without a fabricated quote verified against retrieved evidence")


def check_unmeasured_operand():
    doc = SimpleNamespace(id="trial",name="Journal.txt",pages=None)
    body = "Before: 12. After: not collected."
    hit = (dict(document_id=doc.id,name=doc.name,page=None,chunk_index=0),body)
    drafts = iter(["The change was 12 [1].","Before: 12. After was not collected, so the change is unknown [1]."])
    def decide(messages,schema,**kwargs):
        if schema is ArithmeticVerdict:
            answer=json.loads(messages[-1]["content"])["ответ"]
            return schema(correction=None, reports_calculated_value="change was" in answer)
        if trace.steps.get("tool-1"):
            tool="finish"
            args=dict(answer=next(drafts),citations=[dict(source=1,doc_id="D1",quote=body)],facts=[],confidence="high")
        else:
            tool,args="search",dict(query="observations")
        return schema.model_validate(dict(goal="Compare measurements",review="ok",change="continue",finding="",
            requirements=["computation"],remaining=[dict(task="Compare measurements",tool=tool)],
            function=dict(tool_name_discriminator=tool,**args)))
    trace=Trace(lambda _:None)
    with patch.object(document_agent,"structured",decide),patch.object(document_agent,"retrieve",return_value=[hit]):
        answer,_=document_agent.run("test","What were the readings and their difference?",[doc],[],trace,5)
    assert trace.steps["tool-2"]["outcome"]=="error" and trace.steps["tool-3"]["verdict"]=="ok"
    assert "unknown" in answer and "[1]" in answer


if __name__ == "__main__":
    check_verification_contract()
    check_unmeasured_operand()
    check()
    check_plan_scope()
    check_plan_scope(compact=True)
    check_plan_scope(scoped=True)
    check_unlisted_condition()
    check_new_evidence()
    check_row_boundaries()
    check_selection_fallback()
    check_disconnected_planner()
    check_comparison_evidence()
    check_truncated_json()
    check_missing_operands()
    check_wrapped_quote()
    check_uncited_limit()
    check_final_budget(361, True)
    check_final_budget(410, False)
    check_final_budget(450, False)
