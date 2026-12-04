"""Run independent reference cases through upload, streaming and saved chat."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
from pathlib import Path
import re
from time import monotonic

import requests

EXAMPLES = Path(__file__).resolve().parents[1] / "Примеры"
SETS = {
    "switch": (["*выбранные*.pdf", "*19257*.pdf"], [
        ("mts", "На сколько млрд рублей выросла выручка группы МТС с 2023 по 2024 год?"),
        ("thread", "отверстие под резьбу м16 на 1.5")]),
    "english": (["Microsoft FY2024.txt"], [
        ("revenue", "By how many USD millions did total revenue increase from FY2023 to FY2024?")]),
    "lab": (["Журнал стенда.txt"], [
        ("chart", "Построй диаграмму отклонений времени каждого стенда от среднего в секундах. Сохрани порядок журнала."),
        ("missing", "При каком атмосферном давлении проводились эти измерения?")]),
    "steel": (["*2590*.pdf"], [
        ("scope", "На какой диапазон диаметров распространяется стандарт на круглый прокат?")]),
    "handover": ([("Регламент смены.txt", "При потере пропуска посетитель сообщает координатору зала. "
                 "После 18:00 сообщения о потере пропуска принимает дежурный администратор. "
                 "Для неисправности проектора действует отдельная процедура.")], [
        ("policy", "Кому сообщать о потере пропуска днём?"), ("follow", "А после шести вечера?")]),
}

def check_nominal_pairs(body):
    """Check explicit condition/value pairs. Ambiguous prose needs manual review."""
    text = re.sub(r"(?<=\d),(?=\d)", ".", body.upper().replace("Н", "H").replace("**", ""))
    amounts = re.compile(r"(?<!\d)14\.(?:43|50?)(?!\d)")
    grades = re.compile(r"[4567]([HG])")
    pairs = set()

    def bind(labels, values):
        families = set(grades.findall(labels))
        numbers = {Decimal(n) for n in amounts.findall(values)}
        if families and "ОТКЛ" not in labels:
            stated = {Decimal(v) for v in re.findall(r"(?<![\d.,+−-])(\d+(?:\.\d+)?)\s*[*_]*\s*ММ\b", values)}
            assert stated <= {Decimal("14.43"), Decimal("14.50")}, "other stated nominal diameter requires review"
        if len(families) == len(numbers) == 1:
            pairs.add((families.pop(), numbers.pop()))

    headers = None
    for line in text.splitlines():
        if "СВЕРЛ" in line:
            headers = None
            continue
        if "|" in line:
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", cell) for cell in cells):
                continue
            if any(grades.search(cell) for cell in cells) and not amounts.search(line):
                headers = cells
            elif headers and len(cells) == len(headers):
                for heading, value in zip(headers, cells):
                    bind(heading, value)
            bind(line, line)
        else:
            headers = None
            # Split between two complete claims. Semicolons can also simply
            # separate grades sharing a single value, so keep that case whole.
            if len(set(amounts.findall(line))) <= 1:
                bind(line, line)
            else:
                for clause in re.split(r";|\s+А ДЛЯ\s+|,\s*(?=ДЛЯ\b)", line):
                    bind(clause, clause)
    assert pairs == {("H", Decimal("14.43")), ("G", Decimal("14.50"))}, (
        f"nominal diameter/tolerance pairs require review: {sorted(pairs)}")


def assess(case, answer):
    steps = answer["trace"]
    body = answer["content"]
    citations = [int(n) for n in re.findall(r"#source-(\d+)", body)]
    sources = answer["sources"]
    assert all(0 < n <= len(sources) for n in citations), "invalid citation"
    assert steps[-1].get("outcome") == "verified", "unfinished answer"
    cited = [sources[n-1] for n in citations]
    if case in ("mts", "revenue"):
        is_mts = case == "mts"
        expected = ["703,7", "606,0"] if is_mts else ["245,122", "211,915"]
        target = Decimal("97.7" if is_mts else "33207")
        file = "МТС — Годовой отчёт 2024 — выбранные страницы.pdf" if is_mts else "Microsoft FY2024.txt"
        assert cited and all(s["name"] == file for s in cited), "wrong financial source"
        calc = next((s["calculation"] for s in reversed(steps) if s.get("calculation")), {})
        assert calc and Decimal(calc["value"]) == target and "−" in calc.get("expression", ""), "wrong calculation"
        ops = calc.get("operands", [])
        assert [o["value"] for o in ops] == expected, "wrong operands or period order"
        for op in ops:
            assert re.fullmatch(r"S[1-9]\d*", op["ref"]) and int(op["ref"][1:]) in citations, "uncited operand"
            source = sources[int(op["ref"][1:])-1]
            assert op["quote"] and op["value"] in op["quote"] and op["quote"] in source.get("text",""), "unsupported quote"
        number = r"(?<![\d.,])\d{1,3}(?:[ ,\u00a0\u202f]\d{3})+(?:\.\d+)?|(?<![\d.,])\d+(?:[.,]\d+)?"
        unit = r"млрд\s*(?:руб|₽)" if is_mts else r"(?:USD\s*millions?|(?:million|млн)\s*(?:USD|US dollars?|доллар)|million\b)"
        amounts = re.findall(r"(" + number + r")\s*[*_]*\s*(?:" + unit + ")", body, re.I)
        def amount(token):
            compact = re.sub(r"\s", "", token)
            return Decimal(compact.replace(",", "." if is_mts else ""))
        printed = {amount(token) for token in amounts}
        assert target in printed and printed <= {target, *map(amount, expected)}, "answer amount/unit requires review"
    elif case == "chart":
        analysis = next((s["analysis"] for s in steps if s.get("analysis", {}).get("png")), {})
        assert list(map(Decimal, analysis.get("values", []))) == [-3, 3, -9, 9], "unexpected plotted series"
        assert [p["label"].casefold() for p in analysis["operands"]] == ["альфа","бета","гамма","дельта"], "wrong labels"
        assert cited and all(p["sources"] for p in analysis["operands"]), "missing plotted sources"
    elif case == "missing":
        assert re.search(r"давлен", body, re.I) and re.search(r"нет|не |отсутств|недостат", body, re.I), "missing abstention"
        assert not re.search(r"\d[\d,.]*\s*(?:к?па|мм рт|атм)", body, re.I), "invented pressure"
    elif case == "thread":
        original = next((s for s in cited if s.get("page")==3 and s.get("kind")=="page" and "19257" in s["name"]), {})
        assert original, "missing visual citation to the general table"
        table = [row.split(" | ") for row in original.get("table","").splitlines()]
        source_row = next((row for row in table if row[:2]==["16","1,5"]), [])
        assert source_row[2:4]==["14,43","14,50"], "original row not reproduced"
        assert "6Н" in table[0][2] and "6G" in table[0][3] and "Номин." in table[0][3], "incorrect column headings"
        check_nominal_pairs(body)
        assert "МТС" not in body, "previous topic leaked"
    elif case == "scope":
        assert re.search(r"\b5(?:[,.]0+)?\b", body) and "270" in body and any(s.get("page")==3 for s in cited), "range/source"
    elif case in ("policy", "follow"):
        assert ("координатор" if case=="policy" else "администратор") in body.casefold() and cited, "wrong contact/source"
        if case == "follow":
            assert any(s.get("follow_up") and "пропуск" in s["detail"].casefold() for s in steps), "lost subject"

def suite(base, name):
    docs, questions = SETS[name]
    rows = []
    with requests.Session() as client:
        client.trust_env = False
        r = client.post(base+"/api/sessions", timeout=20)
        r.raise_for_status()
        path = base+"/api/sessions/"+r.json()["id"]
        for doc in docs:
            if isinstance(doc, tuple):
                filename, content = doc[0], doc[1].encode()
            else:
                file = next(EXAMPLES.rglob(doc))
                filename, content = file.name, file.read_bytes()
            client.post(path+"/documents", files={"file":(filename, content)}, timeout=480).raise_for_status()
        for case, q in questions:
            start = monotonic()
            print(f"{case}: question sent", flush=True)
            events = []
            result = None
            with client.post(path+"/messages?stream=true", json={"question":q},stream=True,timeout=(15,720)) as r:
                r.raise_for_status()
                for line in r.iter_lines(chunk_size=512):
                    if not line: continue
                    event=json.loads(line)
                    if "error" in event: raise RuntimeError(event["error"])
                    if "step" in event:
                        s=event["step"]
                        if s["status"]=="done" and (s.get("action") or s["id"] in ("plan-1","queries","rerank")):
                            print(f'{case} {monotonic()-start:.1f}s {s["id"]} {s.get("action",s["title"])}', flush=True)
                        if s.get("python_phase") and (not events or events[-1]!=s["python_phase"]):
                            events.append(s["python_phase"])
                    if "answer" in event: result=event["answer"]
            elapsed = round(monotonic()-start,1)
            assert result, "Missing final stream event"
            saved = client.get(path,timeout=30).json()["messages"][-1]
            assert saved == result or saved["content"] == result["content"] and saved["trace"] == result["trace"]
            status = "OK"
            try: assess(case,result)
            except AssertionError as e: status=str(e) or "failed"
            steps = result["trace"]
            row = dict(case=case, seconds=elapsed, status=status, tools=[
                [s["action"],s.get("outcome","ok"),round(s.get("ms",0)/1000,1)] for s in steps if s.get("action")],
                planning_seconds=round(sum(s.get("ms",0) for s in steps if s["id"].startswith("plan-"))/1000,1),
                phases=events, answer=result["content"], errors=[s["detail"] for s in steps if s.get("outcome")=="error"])
            print(json.dumps(row, ensure_ascii=False),flush=True)
            rows.append(row)
    return rows

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url",required=True)
    parser.add_argument("--sets",nargs="+",choices=SETS,default=list(SETS))
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows=[row for group in pool.map(lambda name: suite(args.url.rstrip("/"),name),args.sets) for row in group]
    if args.out: args.out.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf8")
    raise SystemExit(any(row["status"]!="OK" for row in rows))
