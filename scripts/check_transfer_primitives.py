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
    outcomes = [numbers(args.container), tables(args.container)]
    raise SystemExit(0 if all(outcomes) else 1)
