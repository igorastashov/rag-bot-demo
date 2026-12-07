"""Only verified numeric points cross the IPC boundary to the offline Python worker."""
import ast
import json
import os
import re
import socket
import stat
from decimal import Decimal
from pathlib import Path

from .agent_tools import _operand, operand_sources
from .quantity_units import PREFIX

SOCKET = Path(os.getenv("ANALYSIS_SOCKET", "/ipc/analysis.sock"))


class UnsourcedNumber(ValueError):
    """The program uses a measurement or coefficient without a verified input."""


def _conversion_factors(text):
    factors = {Decimal("0.5"), Decimal(2)}  # halving and doubling
    powers = {0, *(int(m.lastgroup[1:]) for m in PREFIX.finditer(text))}
    factors.update(Decimal(10)**(p-q) for p in powers for q in powers)
    if re.search(r"%|процент|percent|п\.\s*п\.",text,re.I):
        factors.update((Decimal(100), Decimal("0.01")))
    # Permit other common conversions when both units are actually named.
    for dimensions in (
        ((r"с|сек\.?|секунд\w*|s|sec|seconds?",1),(r"мин\.?|минут\w*|min|minutes?",60),
         (r"ч\.?|час(?:а|ов|ы)?|h|hours?",3600),(r"сут(?:ки|ок)|days?",86400)),
        ((r"мм|миллиметр\w*|mm|millimet(?:er|re)s?",1),(r"см|сантиметр\w*|cm|centimet(?:er|re)s?",10),
         (r"м|метр\w*|m|met(?:er|re)s?",1000),(r"км|километр\w*|km|kilomet(?:er|re)s?",1000000),
         (r"дюйм\w*|inch(?:es)?",Decimal("25.4"))),
        ((r"г|грамм\w*|g|grams?",1),(r"кг|килограмм\w*|kg|kilograms?",1000),(r"т|тонн\w*|tonnes?",1000000)),
    ):
        present = [Decimal(scale) for pattern,scale in dimensions
                   if re.search(r"(?<!\w)(?:"+pattern+r")(?!\w)",text,re.I)]
        factors.update(a/b for a in present for b in present)
    prefixes = {"":0,"м":-3,"m":-3,"к":3,"k":3,"М":6,"M":6,"Г":9,"G":9,"Т":12,"T":12}
    for symbol in ("Вт(?:ч)?","W(?:h)?","Дж","J","Па","Pa","Гц","Hz","В","V"):
        exponents = {prefixes[m[1]] for m in re.finditer(r"(?<!\w)([мmкkМMГGТT]?)(?:"+symbol+r")(?!\w)",text)}
        factors.update(Decimal(10)**(p-q) for p in exponents for q in exponents)
    return factors


def _literal_inputs(code, inputs, rows, question, unit):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return  # The worker returns its usual line/column diagnostic.
    for node in ast.walk(tree):
        if isinstance(node, ast.comprehension) and node.ifs:
            raise ValueError(f"Строка {node.ifs[0].lineno}: фильтр внутри генератора недоступен. Используйте числовой выбор в присваивании.")
        if isinstance(node,(ast.If,ast.IfExp)) and (not isinstance(node.test,ast.Compare) or len(node.test.ops)!=1):
            raise ValueError(f"Строка {node.lineno}: условие должно содержать одно сравнение двух чисел.")
    parents = {child:parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    def integer_indices(expr):
        if isinstance(expr, ast.Constant) and type(expr.value) is int:
            yield expr
        elif isinstance(expr, (ast.BinOp, ast.UnaryOp, ast.Slice)):
            for child in ast.iter_child_nodes(expr):
                yield from integer_indices(child)

    # Measurements passed to argmax/argmin inside a subscript are still data.
    # Only the integer offsets and slice bounds themselves are structural.
    index_literals = {part for sub in ast.walk(tree) if isinstance(sub,ast.Subscript)
                      for part in integer_indices(sub.slice)}
    thresholds = _comparison_constants(tree, parents, index_literals)
    checked = {}
    for i, value in enumerate(inputs):
        checked.setdefault(Decimal(value), []).append(i)
    # These factors are meaningful only in scaling a variable, never as a new
    # observation or an additive adjustment. Other factors need S, C or Q.
    units = [question, unit, *(r["quote"] for r in rows)]
    units.extend(r[key]["quote"] for r in rows for key in ("column_quote","scale_quote") if r.get(key))
    factors = _conversion_factors(" ".join(units))

    def term_count(expr):
        if isinstance(expr,ast.BinOp) and isinstance(expr.op,ast.Add):
            return term_count(expr.left) + term_count(expr.right)
        if isinstance(expr,ast.Call) and isinstance(expr.func,ast.Name) and expr.func.id=="sum" and len(expr.args)==1:
            arg=expr.args[0]
            if isinstance(arg,ast.Name) and arg.id=="values":
                return len(inputs)
            if isinstance(arg,(ast.Tuple,ast.List)):
                return len(arg.elts)
        return 1

    def scales_data(expr):
        operation = parents.get(expr)
        if not isinstance(operation,ast.BinOp) or not isinstance(operation.op,(ast.Mult,ast.Div)):
            return False
        other = operation.left if operation.right is expr else operation.right
        if any(isinstance(n,ast.Name) for n in ast.walk(other)):
            return True
        # A reciprocal written as v * (1 / 100) has the same role as v / 100.
        return (isinstance(operation.op,ast.Div) and operation.right is expr and
                isinstance(other,ast.Constant) and other.value==1 and scales_data(operation))

    for atom in ast.walk(tree):
        if not isinstance(atom,ast.Constant) or type(atom.value) not in (int,float) or atom in index_literals:
            continue
        expr = atom
        parent = parents.get(expr)
        number = Decimal(str(atom.value))
        if type(atom.value) is float and Decimal(ast.get_source_segment(code,atom).replace("_","")) != number:
            raise UnsourcedNumber(f"Строка {atom.lineno}: числовой литерал потерял точность. Передайте точное значение через values[i].")
        if isinstance(parent,ast.UnaryOp) and isinstance(parent.op,(ast.USub,ast.UAdd)):
            if isinstance(parent.op,ast.USub):
                number = number.copy_negate()
            expr, parent = parent, parents.get(parent)
        if (type(atom.value) is int and isinstance(parent,ast.Call) and isinstance(parent.func,ast.Name)
                and parent.func.id=="round" and len(parent.args)==2 and parent.args[1] is expr):
            continue
        if number in (0,1,-1) and atom not in thresholds:
            continue
        if number in factors:
            if scales_data(expr):
                continue
            if isinstance(parent,ast.Assign) and len(parent.targets)==1 and isinstance(parent.targets[0],ast.Name):
                name = parent.targets[0].id
                uses = [n for n in ast.walk(tree) if isinstance(n,ast.Name) and n.id==name and isinstance(n.ctx,ast.Load)]
                if uses and all(scales_data(n) for n in uses):
                    continue
        if isinstance(parent,ast.BinOp):
            other = parent.left if parent.right is expr else parent.right
            count = term_count(other)
            if ((isinstance(parent.op,ast.Div) and parent.right is expr and number == count)
                    or (isinstance(parent.op,ast.Mult) and count and number*count==1)):
                continue
        indices = checked.get(number, [])
        if len(indices) != 1:
            raise UnsourcedNumber(f"Строка {atom.lineno}: число {number} должно поступать из проверенного входа. "
                                  "Укажите величину из документа или вопроса в points и используйте values[i]. "
                                  "Коэффициент из процента вычислите из этого входа.")
        rows[indices[0]].setdefault("code_literals",[]).append({"line":atom.lineno,"value":str(number)})


def _comparison_constants(tree, parents, indices):
    """Distinguish a position in a bounded sequence from a threshold on a measurement."""
    writes, reads = {}, {}
    for node in ast.walk(tree):
        if not isinstance(node,ast.Name):
            continue
        if isinstance(node.ctx,ast.Load):
            reads.setdefault(node.id,[]).append(node)
        else:
            parent = parents[node]
            writes.setdefault(node.id,[]).append(parent.value if isinstance(parent,ast.Assign) else None)

    def bounded(expr):
        return isinstance(expr,ast.Constant) and type(expr.value) is int and 0 <= expr.value < 32

    positions = set()
    def known_position(expr):
        return ((isinstance(expr,ast.Call) and isinstance(expr.func,ast.Name) and expr.func.id in ("argmin","argmax"))
                or isinstance(expr,ast.Name) and expr.id in positions)

    def choices(expr):
        if isinstance(expr,ast.IfExp):
            yield from choices(expr.body)
            yield from choices(expr.orelse)
        else:
            yield expr

    for name,expressions in writes.items():
        # A manually picked integer can be an index only when its consumers
        # actually use it as an index, not as a reported empirical quantity.
        used = reads.get(name,[])
        offsets = [v for expr in expressions for v in choices(expr)]
        if used and all(isinstance(parents[n],ast.Subscript) and parents[n].slice is n for n in used) and all(bounded(v) for v in offsets):
            indices.update(offsets)
            positions.add(name)
    while True:
        found = {name for name,exprs in writes.items() if name not in positions and all(
            known_position(v) for expr in exprs for v in choices(expr))}
        if not found:
            break
        positions.update(found)

    def literals(expr, visited):
        if isinstance(expr,ast.UnaryOp):
            yield from literals(expr.operand, visited)
        elif isinstance(expr,ast.Constant):
            yield expr
        elif isinstance(expr,ast.Name) and expr.id not in visited:
            visited.add(expr.id)
            for value in writes.get(expr.id,[]):
                for v in choices(value):
                    yield from literals(v, visited)

    thresholds = set()
    for cond in ast.walk(tree):
        if not isinstance(cond,ast.Compare) or len(cond.comparators)!=1:
            continue
        left, right = cond.left, cond.comparators[0]
        for value,other in ((left,right),(right,left)):
            if known_position(other) and bounded(value):
                indices.add(value)
            else:
                thresholds.update(literals(value, set()))
    return thresholds


def available():
    try:
        return stat.S_ISSOCK(SOCKET.stat().st_mode)
    except OSError:
        return False


def analyze(action, sources, calculations, question, on_execute=None):
    if not any(p.ref.startswith(("S", "C")) for p in action.points):
        raise ValueError("Для анализа нужен хотя бы один операнд из документа.")
    inputs, rows = [], []
    for p in action.points:
        value, ref = _operand(p, sources, calculations, question)
        inputs.append(str(value))
        rows.append({**ref, "label": p.label, "sources": sorted(set(operand_sources(ref["ref"], calculations)))})
    units = " ".join(u for u in (action.unit, action.chart_unit if action.chart != "none" else None) if u)
    _literal_inputs(action.code, inputs, rows, question, units)
    payload = {"code": action.code, "values": inputs, "labels": [p.label for p in action.points], "result_labels":action.result_labels,
               "title": action.title, "unit": action.unit, "chart": action.chart,
               "chart_labels":action.chart_labels, "chart_unit":action.chart_unit}
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(18)
        conn.connect(str(SOCKET))
        conn.sendall(json.dumps(payload, ensure_ascii=False).encode() + b"\n")
        if on_execute:
            on_execute(rows)
        with conn.makefile("rb") as reader:
            raw = reader.readline(1_000_000)
    reply = json.loads(raw)
    if reply.get("error"):
        raise ValueError("Python: " + reply["error"])
    # Older IPC workers did not return labels. Keep stored results readable
    # and reject an incompatible worker for explicitly named outputs.
    labels = reply.get("labels")
    if labels is None:
        if action.result_labels:
            raise ValueError("Для подписей производных результатов требуется обновить числовую песочницу.")
        reply["labels"] = payload["labels"] if len(inputs)==len(reply["values"]) else []
    if action.chart != "none" and "chart_values" not in reply:
        # A legacy worker rendered result regardless of a chart_values assignment.
        if action.chart_unit is not None or action.chart_labels or any(
                isinstance(node, ast.Name) and node.id == "chart_values" for node in ast.walk(ast.parse(action.code))):
            raise ValueError("Для отдельного ряда графика требуется обновить числовую песочницу.")
        if action.chart == "line" and len(reply["values"]) < 2:
            raise ValueError("Для линии нужны минимум две точки. Передайте отдельный ряд chart_values.")
        reply.update(chart_values=reply["values"], chart_labels=reply["labels"], chart_unit=action.unit)
    return {**reply, "code": action.code, "operands": rows, "title": action.title,
            "unit": action.unit, "chart": action.chart}
