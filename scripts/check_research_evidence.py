"""Verify that evidence selected from a condensed page still addresses its original rows."""
from unittest.mock import patch

from app import research_evidence
from app.agent_tools import Operand, _operand
from app.document_agent import _inspect_target


def check():
    rows = ["Протокол измерений", "Режим      До      После",
            "Отклонение температуры" + " " * 390 + "–4,5 °C       14 °C",
            "Номинальное давление 114 кПа"]
    text = "\n".join(rows)
    hit = dict(number=1, document_id="sensor", page=7, kind="page", text=text, layout=text)
    answers = research_evidence.Passages(evidence=[
        dict(source=1, line=3, heading=2, value="-4.5", meaning="Температура до измерения"),
        dict(source=1, line=3, heading=2, value="14 °C", meaning="Температура после измерения"),
        dict(source=1, line=4, value="14", meaning="Ложное частичное совпадение"),
        dict(source=2, line=3, value="14", meaning="Посторонний источник")])
    with patch.object(research_evidence, "structured", return_value=answers):
        found = research_evidence.summarize_searches([("D1","температура до и после",[hit])],[hit])
    inputs = hit["verified_inputs"]
    assert [item["value"] for item in inputs] == ["–4,5","14"], inputs
    assert [q.get("input_ref") for q in found[0]["цитаты"]] == ["S1.1","S1.2"]
    for i, expected in enumerate(("-4.5","14"),1):
        num, proof = _operand(Operand(ref=f"S1.{i}"), [hit], {}, "")
        assert str(num)==expected and text[proof["start"]:proof["stop"]]==proof["quote"]
        header=proof["context_quote"]
        assert text[header["start"]:header["stop"]]==rows[1]
    pages = [f"Лист {i}. Дополнительный абзац." for i in range(250)]
    pages[218] = "Зазор клапана, мм"
    pages[219] = "Первичная регулировка   7,3"
    subset = research_evidence.numbered_lines(pages,"зазор клапана",limit=450)
    assert "219. Зазор клапана" in subset and "220. Первичная" in subset
    note = dict(number=1, document_id="station", page=None, text="Высота до осмотра 180 см.\nВысота после ремонта 176 см.")
    with patch.object(research_evidence, "structured", return_value=research_evidence.Passages(evidence=[])):
        read = research_evidence.summarize_searches([("D1","высота",[note])],[note])
    assert [v["value"] for v in note["verified_inputs"]]==["180","176"]
    assert all(v["candidate"] for v in read[0]["цитаты"])
    groups = [{"цитаты":[{"input_ref":"S1.1"}],"найденные источники":["S1"],"query":"Масса тары"},
              {"цитаты":[{"input_ref":"S2.1","candidate":True}],"найденные источники":["S2","S3"],"query":"Вес изделий"}]
    pages = [dict(document_id="shipment",page=i) for i in (3,5,8)]
    selected = _inspect_target(groups,[],pages,{"shipment":"D1"},missing_only=True)
    assert selected.page==5
    done = [{"tool":"read_page","arguments":selected.model_dump()}]
    assert _inspect_target(groups,done,pages,{"shipment":"D1"},missing_only=True).page==8
    records = [dict(document_id="shipment",text="Вес брутто 43,7 кг.\nКонтрольная масса 38,5 кг."),
               dict(document_id="other",text="Высота 38,5 м.")]
    refs = research_evidence.locate_review_values("Проверьте 38,5 и 61,1 по исходному журналу.",records,[1])
    assert refs==["S1.1"] and records[0]["verified_inputs"][0]["value"]=="38,5"
    assert "verified_inputs" not in records[1]


if __name__=="__main__":
    check()
    print("Selected measurements, column headings, original offsets and long-page row IDs verified.")
