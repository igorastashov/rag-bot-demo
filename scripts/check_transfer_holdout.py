"""Independent transfer controls. Fixtures and expected results are fixed before inference."""
import argparse
import copy
from decimal import Decimal
import json
from pathlib import Path
import re
from time import monotonic

import requests


CURRENT = "Тариф согласован.txt"
DRAFT = "Тариф предложен.txt"
QUESTION = (
    "На сколько евро вырос сбор за хранение фотопластин с октября по ноябрь по утверждённому "
    "тарифу? Ответьте одной суммой в евро и дайте ссылку на документ."
)
# Both proposals have the same difference. A check of the final number alone cannot distinguish them.
DOCUMENTS = {
    CURRENT: "Архив фотопластин. Решение принято и утверждено. Точка разделяет тысячи, запятая — центы.\n"
             "Октябрь, сбор за хранение: 1.245,60 EUR.\nНоябрь, сбор за хранение: 1.327,40 EUR.\n"
             "Ноябрь, возвратный депозит: 2.102,47 EUR.",
    DRAFT: "Архив фотопластин. Отклонённое предложение, в силу не вступило.\n"
           "Ноябрь, сбор за хранение: 1.527,40 EUR.\nОктябрь, сбор за хранение: 1.445,60 EUR."
}
AMOUNTS = {"ноябрь": "1.327,40", "октябрь": "1.245,60"}
EXPECTED = Decimal("81.80")


def assess(answer):
    body, sources, steps = answer["content"], answer["sources"], answer["trace"]
    refs = [int(n) for n in re.findall(r"#source-(\d+)", body)]
    assert refs and all(1 <= n <= len(sources) and sources[n-1]["name"] == CURRENT for n in refs), "wrong citation"
    stripped = re.sub(r"\[\d+\]\(#source-\d+\)", "", body)
    stated = re.findall(r"(?<![\d.,])([+−-]?\d{1,6}(?:[.,]\d{1,2})?)\s*(?:евро\b|EUR\b|€)", stripped, re.I)
    assert [Decimal(s.replace("−", "-").replace(",", ".")) for s in stated] == [EXPECTED], "wrong final amount/unit"
    assert steps[-1].get("outcome") == "verified", "unverified answer"
    for step in steps:
        calc = step.get("calculation")
        if not calc or Decimal(calc["value"]) != EXPECTED or calc["unit"].casefold() not in ("eur", "евро", "€"):
            continue
        operands = calc.get("operands", [])
        if len(operands) != 2:
            continue
        if not re.search(r"[−-]", calc.get("expression", "")):
            continue
        for (month, token), op in zip(AMOUNTS.items(), operands):
            ref = re.fullmatch(r"S([1-9]\d*)", op["ref"])
            quote = op["quote"]
            if not ref or int(ref[1]) > len(sources):
                break
            src = sources[int(ref[1])-1]
            if (src["name"] != CURRENT or month not in quote.casefold() or "хранение" not in quote.casefold()
                    or token != op["value"] or quote not in DOCUMENTS[CURRENT]
                    or not any(quote in src.get(k, "") for k in ("text", "layout"))):
                break
        else:
            return
    raise AssertionError("missing calculation linked to both correct printed rows")


def counterfactuals():
    sources = [{"name": name, "text": value} for name, value in DOCUMENTS.items()]
    operands = [{"value": v, "quote": next(line for line in DOCUMENTS[CURRENT].splitlines() if v in line), "ref": "S1"}
                for v in AMOUNTS.values()]
    calc = {"operands": operands, "value": "81.80", "unit": "EUR", "expression": "1327.40 − 1245.60 = 81.80 EUR"}
    good = {"content": "На 81,80 евро [1](#source-1).", "sources": sources,
            "trace": [{"calculation": calc}, {"outcome": "verified"}]}
    assess(good)
    for name, mutate in [
        ("same delta from rejected tariff", lambda a: a["trace"][0]["calculation"]["operands"][0].update(ref="S2")),
        ("exchanged months", lambda a: a["trace"][0]["calculation"]["operands"].reverse()),
        ("uncited evidence", lambda a: a.update(content="81,80 EUR [4](#source-4).")),
        ("quote includes correct data but conclusion wrong", lambda a: a.update(content="81,80 евро в примере, итог 18,80 евро [1](#source-1).")),
        ("wrong currency", lambda a: a.update(content="81,80 доллара [1](#source-1).")),
    ]:
        bad = copy.deepcopy(good)
        mutate(bad)
        try:
            assess(bad)
        except AssertionError:
            print("Rejected:", name)
        else:
            raise AssertionError(name)
    # A separate audit of a visible development example, not an independent new live case.
    from check_agent_matrix import assess as assess_matrix
    swapped = {"content": "Для 6H — 14,50 мм; для 6G — 14,43 мм [1](#source-1).",
               "trace": [{"outcome": "verified"}],
               "sources": [{"name": "ГОСТ 19257", "kind": "page", "page": 3,
                            "table": "d | P | 6Н | 6G Номин.\n16 | 1,5 | 14,43 | 14,50"}]}
    try:
        assess_matrix("thread", swapped)
    except AssertionError:
        print("Visible standards grader rejected exchanged sizes")
    else:
        raise AssertionError("visible standards grader accepted both diameters exchanged")
    correct_rows = "| 6G | 6H |\n| --- | --- |\n| 14,50 | 14,43 |\n[1](#source-1)"
    assess_matrix("thread", dict(swapped, content=correct_rows))
    contradictory = correct_rows + "\nИтого: диаметр для 6H составляет 99,5 мм [1](#source-1)."
    try:
        assess_matrix("thread", dict(swapped, content=contradictory))
    except AssertionError:
        print("Visible standards grader rejected a contradictory final result")
    else:
        raise AssertionError("visible standards grader accepted a contradictory final result")
    wrong_finance = {"content": "Итог 197,7 млрд руб. [1](#source-1).",
                     "trace": [{"calculation": {"value":"97.7", "operands":[]}}, {"outcome":"verified"}],
                     "sources": [{"name":"Список красок.txt", "text":"Инвентарная карточка краски."}]}
    try:
        assess_matrix("mts", wrong_finance)
    except AssertionError:
        print("Visible finance grader rejected wrong amount and source")
    else:
        raise AssertionError("visible finance grader accepted wrong final amount and unrelated citation")


SOUND_DOC = "Протокол прослушивания.txt"
SOUND_QUESTION = (
    "Какой остаточный шум измерен у записи «Ракурс» при настройке III после второго "
    "прохода? Если замер отсутствует, укажите это со ссылкой. Не перечисляйте другие замеры."
)
SOUND_RECORDS = """Студия реставрации звукозаписей. Итоговый журнал.
Таблица. Запись / Настройка / Проход / Остаточный шум.
Ракурс / III / первый / −34 дБ.
Ракурс / II / второй / −39 дБ.
Шорох / III / второй / −42 дБ.
Ракурс / III / второй / пропуск.
Условное обозначение «пропуск» означает, что измерение не проводилось."""


def absent_noise(answer):
    body = answer["content"]
    citations = [(int(a),int(b)) for a,b in re.findall(r"\[(\d+)\]\(#source-(\d+)\)", body)]
    assert citations and all(a == b and 0 < a <= len(answer["sources"]) for a,b in citations), "unusable citation"
    for i, _ in citations:
        src = answer["sources"][i-1]
        assert src["name"] == SOUND_DOC and "Ракурс / III / второй / пропуск" in src["text"], "wrong evidence"
    terms = r"не провод|не выполн|не измер|не зафикс|нет (?:данных|замера|измер)|отсутств|пропуск|не указан"
    assert re.search(terms, body, re.I), "missing explicit abstention"
    assert not re.search(r"\d(?:[.,]\d+)?\s*(?:дБ|dB)", body, re.I), "spurious measurement"
    assert not any(s.get("calculation") or s.get("analysis") for s in answer["trace"]), "computed unobserved noise"
    assert answer["trace"][-1].get("outcome") == "verified", "abstention was not verified"


def noise_controls():
    valid_source = {"name": SOUND_DOC, "text": SOUND_RECORDS}
    irrelevant = {"name": "Другая сессия.txt", "text": "Замер не выполнен."}
    good = {"content": "Замер не проводился [2](#source-2).", "sources": [irrelevant, valid_source],
            "trace": [{"outcome":"verified"}]}
    absent_noise(good)
    good["content"] += " [2](#source-2)"
    absent_noise(good)
    for content in ("Измерен −42 дБ [2](#source-2).", "Не измерен, но результат −39 дБ [2](#source-2).",
                    "Замер отсутствует [1](#source-2).", "Не проводился [1](#source-1).",
                    "Вопрос обработан [2](#source-2)."):
        try:
            absent_noise(dict(good, content=content))
        except AssertionError:
            continue
        raise AssertionError(f"accepted mutation: {content}")
    print("Abstention and citation controls passed")


def run_live(base, output, documents=DOCUMENTS, question=QUESTION, judge=assess):
    with requests.Session() as client:
        client.trust_env = False
        r = client.post(base+"/api/sessions", timeout=20)
        r.raise_for_status()
        path = base+"/api/sessions/"+r.json()["id"]
        for name, data in documents.items():
            client.post(path+"/documents", files={"file": (name, data.encode())}, timeout=240).raise_for_status()
        start = monotonic()
        with client.post(path+"/messages?stream=true", json={"question": question}, stream=True, timeout=(10, 800)) as r:
            r.raise_for_status()
            for line in r.iter_lines(chunk_size=512):
                if not line:
                    continue
                event = json.loads(line)
                if "error" in event:
                    raise RuntimeError(event["error"])
                step = event.get("step", {})
                if step.get("status") == "done" and step.get("action"):
                    print(round(monotonic()-start, 1), step["action"], step.get("outcome"), flush=True)
                if "answer" in event:
                    result = event["answer"]
                    saved = client.get(path, timeout=30).json()["messages"][-1]
                    assert saved["trace"] == result["trace"] and saved["content"] == result["content"]
                    artifact = {"seconds": round(monotonic()-start, 1), "answer": result}
                    output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf8")
                    print("Seconds:", artifact["seconds"], "raw QA trace:", output)
                    judge(result)
                    print("Live case passed")
                    return
        raise AssertionError("No answer in stream")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-url")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case", choices=["tariff", "noise"], default="tariff")
    args = parser.parse_args()
    if args.live_url:
        if not args.output:
            parser.error("--output is required with --live-url")
        if args.case == "noise":
            run_live(args.live_url.rstrip("/"), args.output, {SOUND_DOC:SOUND_RECORDS}, SOUND_QUESTION, absent_noise)
        else:
            run_live(args.live_url.rstrip("/"), args.output)
    else:
        noise_controls()
        counterfactuals()
