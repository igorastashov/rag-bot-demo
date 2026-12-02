"""Only verified numeric points cross the IPC boundary to the offline Python worker."""
import json
import os
import socket
import stat
from pathlib import Path

from .agent_tools import _operand

SOCKET = Path(os.getenv("ANALYSIS_SOCKET", "/ipc/analysis.sock"))


def available():
    try:
        return stat.S_ISSOCK(SOCKET.stat().st_mode)
    except OSError:
        return False


def analyze(action, sources, calculations, question):
    if not any(p.ref.startswith(("S", "C")) for p in action.points):
        raise ValueError("Для анализа нужен хотя бы один операнд из документа.")
    inputs, rows = [], []
    def origins(ref):
        if ref.startswith("S"):
            return [int(ref[1:])]
        return [n for op in calculations.get(ref, {}).get("operands", []) for n in origins(op["ref"])]
    for p in action.points:
        value, ref = _operand(p, sources, calculations, question)
        inputs.append(str(value))
        rows.append({**ref, "label": p.label, "sources": sorted(set(origins(p.ref)))})
    payload = {"code": action.code, "values": inputs, "labels": [p.label for p in action.points],
               "title": action.title, "unit": action.unit, "chart": action.chart}
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(18)
        conn.connect(str(SOCKET))
        conn.sendall(json.dumps(payload, ensure_ascii=False).encode() + b"\n")
        with conn.makefile("rb") as reader:
            raw = reader.readline(1_000_000)
    reply = json.loads(raw)
    if reply.get("error"):
        raise ValueError("Python: " + reply["error"])
    return {**reply, "code": action.code, "operands": rows, "title": action.title,
            "unit": action.unit, "chart": action.chart}
