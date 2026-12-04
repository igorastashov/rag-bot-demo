"""Replay compound document questions in new isolated sessions. Gold stays outside model prompts."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import time

import requests


RUSAL = "Сравните численность сотрудников РУСАЛа на условиях полной занятости по каждой стране за 2022 и 2025 годы. Покажите изменения, где рост и снижение были наибольшими, и отдельно сопоставьте сумму приведённых строк с опубликованными итогами. Укажите источник."
COUNTRIES = {
    "Россия": (49207, 51445), "Армения": (649, 476), "Ямайка": (660, 676),
    "Гвинея": (3847, 4053), "Ирландия": (459, 459), "Гайана": (98, 76),
    "Швеция": (458, 456), "Другие страны": (670, 754),
}
PUBLISHED = (57734, 58395)
OBSERVED = (("Лира", "0", "33"), ("Перо", "9", "не наблюдался"), ("Руна", "18", "31"))
EXPECTED = {
    "rusal": {"pdf_page": 253, "printed_pages": [502, 503],
              "country_rows": COUNTRIES, "published_totals": PUBLISHED, "row_sums": (56048, 58395),
              "difference_2022": 1686, "largest_growth": ["Россия", 2238], "largest_drop": ["Армения", -173]},
    "incomplete": {"pdf_page": 2, "east": [0, 9, 9], "west": [33, None, None],
                   "total": [33, None, None], "zero_is_observed": True},
    "complete": {"pdf_page": 2, "east": [0,18,18], "west": [33,31,-2], "total": [33,49,16],
                 "largest_contribution": "Восточный сектор", "rejected_measurements": None},
}
QUESTIONS = {
    "rusal": RUSAL,
    "incomplete": "Сопоставьте подтверждённые следы в сеансах «Лира» и «Перо» по каждому сектору. "
                  "Как изменилась величина по каждому из них и можно ли определить, на сколько изменилась общая сумма? Дайте ссылку на основание.",
    "complete": "А между «Лирой» и «Руной» на сколько изменилось общее число подтверждённых следов, "
                "какой сектор дал наибольший вклад и сколько следов во время «Руны» было отклонено наблюдателями? Укажите источник.",
}


def observing_log():
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Table, TableStyle

    fonts = [Path(os.environ.get("WINDIR","."))/"Fonts/arial.ttf",
             Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]
    font = next((f for f in fonts if f.exists()), None)
    if not font:
        raise RuntimeError("Нужен Arial или DejaVu Sans для кириллицы в учебном PDF")
    pdfmetrics.registerFont(TTFont("AuditSans",str(font)))
    output = BytesIO()
    pdf = canvas.Canvas(output, pagesize=A4, invariant=True)
    pdf.setAuthor("Учебный пример")
    pdf.setTitle("Атлас ночных наблюдений")
    pages = [
        ("Расчётная программа наблюдений", "Значения в программе — прогноз, составленный до сеансов.",
         [("Лира","6","28"), ("Перо","14","27"), ("Руна","24","38")],
         ["Для «Руны» ожидалось также 4 отклонённых следа."]),
        ("Итоговый журнал станции", "Число фактически подтверждённых следов в двух непересекающихся секторах.",
         OBSERVED, ["Ноль означает, что сектор наблюдался и подтверждённых следов не было.",
                    "«Не наблюдался» означает отсутствие измерения.",
                    "Число отклонённых следов в итоговом журнале не регистрируется."]),
    ]
    for i, (heading, intro, rows, notes) in enumerate(pages, 1):
        pdf.setFont("AuditSans",19); pdf.drawString(43,760,heading)
        pdf.setFont("AuditSans",10); pdf.drawString(43,728,intro)
        table=Table([("Сеанс", "Восточный сектор", "Западный сектор"), *rows],
                    colWidths=[125,150,155], rowHeights=29)
        table.setStyle(TableStyle([("FONTNAME",(0,0),(-1,-1),"AuditSans"),("FONTSIZE",(0,0),(-1,-1),11),
                                   ("GRID",(0,0),(-1,-1),.6,"#806f62"),("VALIGN",(0,0),(-1,-1),"MIDDLE")]))
        table.wrapOn(pdf,500,500); table.drawOn(pdf,43,576)
        for j,note in enumerate(notes): pdf.drawString(43,540-j*19,note)
        pdf.drawString(43,44,"Учебный журнал станции «Грань»"); pdf.drawRightString(545,44,str(i))
        pdf.showPage()
    pdf.save()
    return output.getvalue()


def wait_ready(client, url, job):
    start=time.monotonic()
    last=None
    while True:
        response=client.get(url+"/activity",timeout=60)
        response.raise_for_status()
        item=next(j for j in response.json()["jobs"] if j["id"]==job)
        state=(item["stage"],item["done"],item["total"])
        if state!=last:
            print("upload",round(time.monotonic()-start,1),*state,flush=True)
            last=state
        if state[0]=="ready": return
        if state[0]=="error": raise RuntimeError(item.get("detail"))
        time.sleep(4)


def ask(client, url, name, directory):
    start=time.monotonic()
    answer=None
    with client.post(url+"/messages?stream=true",json={"question":QUESTIONS[name]},
                     stream=True,timeout=(20,1200)) as r:
        r.raise_for_status()
        for raw in r.iter_lines(chunk_size=512):
            if not raw: continue
            event=json.loads(raw)
            if "error" in event: raise RuntimeError(event["error"])
            s=event.get("step",{})
            if s.get("status")=="done" and s.get("action"):
                print(name,round(time.monotonic()-start,1),s["action"],s.get("outcome"),flush=True)
                if s.get("outcome")=="error":
                    print(s.get("detail",""),flush=True)
            if "answer" in event: answer=event["answer"]
    if not answer: raise RuntimeError("Поток не вернул ответ")
    seconds=round(time.monotonic()-start,1)
    reply=client.get(url,timeout=60); reply.raise_for_status()
    saved=reply.json()["messages"][-1]
    assert saved["trace"]==answer["trace"] and saved["content"]==answer["content"]
    references=[]
    for n in sorted(set(int(x) for x in re.findall(r"#source-(\d+)",answer["content"]))):
        assert 1<=n<=len(answer["sources"])
        source=answer["sources"][n-1]
        references.append({"number":n,"page":source.get("page"),"name":source.get("name")})
    record={"case":name,"question":QUESTIONS[name],"reference":EXPECTED[name],"seconds":seconds,
            "cited":references,"answer":answer}
    (directory/f"{name}.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    print(name,seconds,answer["trace"][-1].get("outcome"),references,answer["content"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--case",choices=["rusal","observations"],required=True)
    parser.add_argument("--pdf",type=Path,help="Исходный полный отчёт РУСАЛа")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--gate",type=Path,help="Дождаться появления файла перед первым вопросом")
    parser.add_argument("--state",type=Path,help="Приватный временный файл для возобновления собственной тестовой сессии")
    opts=parser.parse_args()
    if opts.case=="rusal" and not opts.pdf: parser.error("--pdf is required for rusal")
    opts.out.mkdir(exist_ok=True,parents=True)
    if opts.case=="rusal":
        name,content=opts.pdf.name,opts.pdf.read_bytes()
        cases=["rusal"]
    else:
        name,content="Атлас ночных наблюдений.pdf",observing_log()
        cases=["incomplete","complete"]
    with requests.Session() as client:
        client.trust_env=False
        base=opts.url.rstrip("/")+"/api/sessions"
        digest=sha256(content).hexdigest()
        if opts.state and opts.state.exists():
            saved=json.loads(opts.state.read_text(encoding="utf-8"))
            if saved["base"]!=base or saved["digest"]!=digest: raise ValueError("Сохранена другая проверка")
            client.cookies.update(saved["cookies"])
            url,job=base+"/"+saved["session"], saved["job"]
        else:
            r=client.post(base,timeout=30);r.raise_for_status()
            session=r.json()["id"]; url=base+"/"+session
            r=client.post(url+"/documents?background=true",files={"file":(name,content,"application/pdf")},timeout=180)
            r.raise_for_status();job=r.json()["job_id"]
            if opts.state:
                details={"base":base,"digest":digest,"session":session,"job":job,"cookies":client.cookies.get_dict()}
                with os.fdopen(os.open(opts.state,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w",encoding="utf-8") as file:
                    json.dump(details,file)
        wait_ready(client,url,job)
        while opts.gate and not opts.gate.exists(): time.sleep(2)
        for case in cases: ask(client,url,case,opts.out)


if __name__=="__main__":
    main()
