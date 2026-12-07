"""Exercise production source-number parsing and real ruled PDF extraction in an existing QA container."""
import argparse
from decimal import Decimal
from io import BytesIO
import json
import os
import subprocess


def execute(container, code, data):
    args = ["docker.exe" if os.name == "nt" else "docker", "exec", "-i", container, "python", "-c", code]
    return subprocess.run(args, input=data, capture_output=True, check=True).stdout.decode("utf8")


def numbers(container):
    tokens = ["1245,60", "1 245,60", "1,245.60", "1.245,60"]
    cases = [(token, token, "1245.60") for token in tokens]
    cases.extend([("1.245,60", "1.245", None), ("1.245,60", "60", None)])
    code = """
import json, sys
from app.agent_tools import Operand, _operand
rows = []
for printed, value, goal in json.load(sys.stdin):
    quote = "approved amount: " + printed + " EUR"
    try:
        value = str(_operand(Operand(ref="S1", quote=quote, value=value), [{"text":quote}], {}, "")[0])
    except ValueError:
        value = None
    rows.append(value)
print(json.dumps(rows))
"""
    values = json.loads(execute(container, code, json.dumps(cases).encode()))
    for case, actual in zip(cases, values):
        print(f"source={case[0]!r}, operand={case[1]!r}: expected {case[2]}, got {actual}")
    return len(values) == len(cases) and all(
        actual is None if expected is None else actual is not None and Decimal(actual) == Decimal(expected)
        for (_, _, expected), actual in zip(cases, values)
    )


def units(container):
    code = """
from app.agent_tools import Calculate, Operand, _operand, calculate
from decimal import Decimal
def resolve(text, quote, value, scale="printed", metadata=None):
    src = {"text":text, "document_id":"independent", **(metadata or {})}
    amount, proof = _operand(Operand(ref="S1",quote=quote,value=value,scale=scale), [src], {}, "")
    field = src[proof["field"]]
    assert field[proof["start"]:proof["stop"]] == proof["quote"]
    assert Decimal(proof["input_value"]) == amount and proof["doc_id"] == "independent"
    if "scale_quote" in proof:
        heading = proof["scale_quote"]
        assert field[heading["start"]:heading["stop"]] == heading["quote"]
    return amount,proof

for printed, target, base in [
    ("2.73 billion EUR","2.73",2730000000),
    ("(1,26) миллиона литров","(1,26)",-1260000),
    ("7,8 тыс. наблюдений","7800",7800),
    ("1 089,35 млн руб.","1089350000",1089350000),
    ("0,0042 трлн рублей","0,0042",4200000000),
]:
    result,proof=resolve(printed,printed,target,"base")
    assert result==base and proof["value"] in printed

row = "Клён | Счётчик (тыс. экземпляров) | 7,8"
assert resolve(row,row,"7800",metadata={"table_row":True})[0]==7800
assert resolve("","Смена | 0,85 млн","850000",metadata={"kind":"page","table":"Смена | 0,85 млн","layout":""})[0]==850000
for body,quote,value in [
    ("А: 2 млн. Б: 2 тыс.","2","2000000"),
    ("Насос: 4,25 литра. Резерв: 6 млн л.","Насос: 4,25 литра","4250000"),
    ("100 тыс. руб.","100 млн руб.","100000000"),
    ("Баланс (7,6) млн","7,6","7600000"),
    ("Медный блок 15 кг","Медный блок 15 кг","15000"),
    ("Шкаф 5 | Единицы | 2","2","2000000"),
    ("2 million 400 thousand","2 million","2000000"),
    ("1 млн руб./тыс. чел.","1 млн руб./тыс. чел.","1000000"),
]:
    try: resolve(body,quote,value)
    except ValueError: pass
    else: raise AssertionError((body,quote,value))

pair = Calculate(operation="subtract",unit="млн литров",
    left=Operand(ref="S1",quote="Резерв 4 млн литров",value="4"),
    right=Operand(ref="S1",quote="Брак 700 тыс. литров",value="700"))
result=calculate(pair,[{"text":"Резерв 4 млн литров. Брак 700 тыс. литров."}],{},"")
assert result["value"]=="3.3" and Decimal(result["operands"][1]["input_value"])==Decimal(".7")
foreign = Calculate(operation="add",unit="EUR",left=Operand(ref="S1",quote="3 million EUR",value="3"),
                    right=Operand(ref="S1",quote="4 billion USD",value="4"))
try: calculate(foreign,[{"text":"3 million EUR. 4 billion USD."}],{},"")
except ValueError: pass
else: raise AssertionError("different currencies added")

layout = "\\n".join(("     Observation volume, thousands of samples",
                     "     Channel             2019       2024     Change, %",
                     "     Quartz               1.6        2.4        50.0"))
meta = {"kind":"page","layout":layout}
value,proof=resolve("","2.4","2400",metadata=meta)
assert value==2400 and proof["column_quote"]["quote"].endswith("2024")
for bad in [layout.replace("     Observation","                     Observation"),
            layout.replace("thousands of samples","millions of samples"),layout.replace("Quartz","Mix, %")]:
    try: resolve("","2.4","2400",metadata={"kind":"page","layout":bad})
    except ValueError: pass
    else: raise AssertionError(bad)
try: resolve("","50.0","50000",metadata=meta)
except ValueError: pass
else: raise AssertionError("percent column was scaled as an amount")
print("Verified exact printed operands, scales, citations, table cells and mixed-magnitude addition.")
"""
    print(execute(container,code,b"").strip())
    return True


def ruled(rows):
    from reportlab.pdfgen import canvas
    buf = BytesIO()
    pdf = canvas.Canvas(buf, pagesize=(440, 260))
    top, h, w = 230, 28, 100
    for i in range(len(rows) + 1):
        pdf.line(20, top-i*h, 20+4*w, top-i*h)
    for j in range(5):
        pdf.line(20+j*w, top, 20+j*w, top-len(rows)*h)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            pdf.drawString(26+j*w, top-(i+1)*h+8, value)
    pdf.save()
    return buf.getvalue()


def tables(container):
    code = """
from io import BytesIO
import pdfplumber, sys
from app.table_evidence import table_text
with pdfplumber.open(BytesIO(sys.stdin.buffer.read())) as doc:
    print(table_text(doc.pages[0], b""))
"""
    header = ("Specimen", "Tray", "Sampled", "Sent")
    records = [("Luna", "Yellow", "12", "pending"), ("Cedar", "Red", "7", "pending"),
               ("Rook", "Amber", "14", "3"), ("Wren", "Red", "4", "2")]
    success = True
    for name, data in [("missing first", records), ("complete first", list(reversed(records)))]:
        output = execute(container, code, ruled([header, *data])).strip()
        rows = [tuple(line.split(" | ")) for line in output.splitlines()]
        valid = rows == [header, *data]
        if not valid:
            print(output)
        print(name, "OK" if valid else "FAIL")
        success = valid and success
    return success


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", default="drop-rag-workspace")
    args = parser.parse_args()
    outcomes = [numbers(args.container), units(args.container), tables(args.container)]
    raise SystemExit(0 if all(outcomes) else 1)
