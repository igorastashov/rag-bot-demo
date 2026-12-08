"""Evaluate bounded numerical Python and draw a chart from the returned series."""
import ast
import base64
from copy import deepcopy
from decimal import Decimal
from io import BytesIO
import json
import operator
import re
import statistics
import sys
import textwrap

CODE_CHARS = 4096
MAX_ASSIGNMENTS = 40
MAX_AST_NODES = 550


def _extreme_index(series, choose):
    if not isinstance(series, (list, tuple)) or not 1 <= len(series) <= 32:
        raise ValueError("Для argmax и argmin нужен числовой ряд от 1 до 32 значений")
    numbers = [Decimal(value) for value in _numbers(series)]
    return choose(range(len(numbers)), key=numbers.__getitem__)


FUNCTIONS = {"sum": sum, "min": min, "max": max, "len": len, "round": round, "abs": abs,
             "mean": statistics.mean, "median": statistics.median,
             "argmax": lambda series: _extreme_index(series, max),
             "argmin": lambda series: _extreme_index(series, min)}
ALLOWED = (ast.Module, ast.Assign, ast.Expr, ast.Name, ast.Load, ast.Store, ast.Constant, ast.List,
           ast.Tuple, ast.Subscript, ast.Slice, ast.ListComp, ast.GeneratorExp, ast.comprehension, ast.Call,
           ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd, ast.For, ast.AugAssign,
           ast.If, ast.IfExp, ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)


OPERATIONS = {"Add": operator.add, "Sub": operator.sub, "Mult": operator.mul, "Div": operator.truediv}
COMPARISONS = {"Eq":operator.eq, "NotEq":operator.ne, "Lt":operator.lt, "LtE":operator.le,
               "Gt":operator.gt, "GtE":operator.ge}


def arithmetic(op, left, right):
    if type(left) not in (int, Decimal) or type(right) not in (int, Decimal):
        raise ValueError("Арифметика применяется к отдельным значениям ряда")
    result = OPERATIONS[op](Decimal(left), Decimal(right))
    if not result.is_finite() or (result and abs(result.adjusted()) > 60):
        raise ValueError("Вычисление вышло за пределы числового диапазона")
    return result


class NumericExpressions(ast.NodeTransformer):
    def visit_BinOp(self, node):
        return ast.copy_location(ast.Call(ast.Name("checked_op", ast.Load()),
            [ast.Constant(type(node.op).__name__), self.visit(node.left), self.visit(node.right)], []), node)

    def visit_Constant(self, node):
        if type(node.value) is float:
            return ast.copy_location(ast.Call(ast.Name("decimal_literal", ast.Load()),
                                              [ast.Constant(str(node.value))], []), node)
        return node


def _grounded(expr, names):
    """Each plotted item must read the input data, including inside comprehensions."""
    if isinstance(expr, ast.Name):
        return expr.id in names
    if isinstance(expr, (ast.List, ast.Tuple)):
        return bool(expr.elts) and all(_grounded(item, names) for item in expr.elts)
    if isinstance(expr, (ast.GeneratorExp, ast.ListComp)):
        return _grounded(expr.elt, names | {expr.generators[0].target.id})
    if isinstance(expr, ast.Subscript):
        return _grounded(expr.value, names)
    if isinstance(expr, ast.Call):
        args = expr.args[:1] if expr.func.id == "round" else expr.args
        return any(_grounded(arg, names) for arg in args)
    if isinstance(expr, ast.BinOp):
        return _grounded(expr.left, names) or _grounded(expr.right, names)
    if isinstance(expr, ast.UnaryOp):
        return _grounded(expr.operand, names)
    if isinstance(expr, ast.Compare):
        return _grounded(expr.left, names) or _grounded(expr.comparators[0], names)
    return False


def evaluate(code, values, cells=None, *, plot=None):
    if not isinstance(code, str) or not code.strip() or len(code) > CODE_CHARS:
        raise ValueError(f"Допустимая длина программы от 1 до {CODE_CHARS} символов")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"Строка {exc.lineno}, позиция {exc.offset}: {exc.msg}. Передайте только выражения Python без оформления Markdown, например result = sum(values).") from exc
    if not tree.body:
        raise ValueError("Нужна программа с результатом в result")
    if isinstance(tree.body[-1], ast.Expr):
        expression = tree.body[-1]
        tree.body[-1] = ast.copy_location(ast.Assign([ast.Name("result", ast.Store())], expression.value), expression)
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise ValueError(f"Упростите выражения: допустимо до {MAX_AST_NODES} узлов программы")
    if sum(isinstance(n, (ast.Assign, ast.AugAssign)) for n in nodes) > MAX_ASSIGNMENTS:
        raise ValueError(f"Допустимо до {MAX_ASSIGNMENTS} присваиваний вместе с result")
    tests = {n.test for n in nodes if isinstance(n, (ast.If,ast.IfExp))}
    choices = {n.value for n in nodes if isinstance(n,(ast.Assign,ast.AugAssign))}
    choices.update(v for n in nodes if isinstance(n,ast.IfExp) for v in (n.body,n.orelse))
    reserved = {*FUNCTIONS, "values", "checked_op", "decimal_literal"}
    for n in nodes:
        if not isinstance(n, ALLOWED):
            raise ValueError(f"Строка {getattr(n,'lineno',1)}: {type(n).__name__} недоступен. Используйте числовые присваивания, values[i], sum(values) и result.")
        if isinstance(n, ast.Constant) and (type(n.value) not in (int, float) or abs(n.value) > 10000):
            raise ValueError("Используйте числа документа через values")
        if isinstance(n, ast.Name) and not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]{0,31}", n.id):
            raise ValueError("Используйте простые имена переменных")
        if isinstance(n, (ast.If, ast.IfExp)):
            if not isinstance(n.test,ast.Compare) or any(isinstance(c,(ast.For,ast.comprehension)) for c in ast.walk(n)):
                raise ValueError(f"Строка {n.lineno}: для выбора нужно одно числовое сравнение и ветви без циклов.")
            if isinstance(n,ast.IfExp) and n not in choices:
                raise ValueError(f"Строка {n.lineno}: тернарный выбор запишите как значение присваивания.")
            if isinstance(n,ast.If) and any(not isinstance(s,(ast.Assign,ast.AugAssign,ast.If)) for s in n.body+n.orelse):
                raise ValueError(f"Строка {n.lineno}: в ветвях допустимы только присваивания и числовой выбор.")
        if isinstance(n,ast.Compare) and (n not in tests or len(n.ops)!=1 or type(n.ops[0]).__name__ not in COMPARISONS):
            raise ValueError(f"Строка {n.lineno}: в условии сравните два числа с помощью ==, !=, <, <=, > или >=.")
        if isinstance(n, ast.Assign) and (len(n.targets) != 1 or not isinstance(n.targets[0], ast.Name)
                or n.targets[0].id in reserved):
            raise ValueError("Можно присваивать только числовым переменным")
        if isinstance(n,ast.AugAssign) and (not isinstance(n.target,ast.Name) or n.target.id in reserved):
            raise ValueError("Изменять можно только собственную числовую переменную")
        if isinstance(n,ast.For) and (not isinstance(n.iter,ast.Name) or n.iter.id!="values"
                or not isinstance(n.target,ast.Name) or n.target.id in reserved or n.orelse
                or any(not isinstance(s,(ast.Assign,ast.AugAssign)) for s in n.body)
                or any(isinstance(c,(ast.ListComp,ast.GeneratorExp)) for c in ast.walk(n))):
            raise ValueError(f"Строка {n.lineno}: используйте for x in values с числовыми присваиваниями внутри.")
        if isinstance(n, ast.Call) and (not isinstance(n.func, ast.Name) or n.func.id not in FUNCTIONS or n.keywords):
            raise ValueError("Доступны sum, min, max, argmin, argmax, mean, median, len, round, abs")
        if isinstance(n,(ast.ListComp,ast.GeneratorExp)) and (len(n.generators) != 1 or
                any(isinstance(c,(ast.ListComp,ast.GeneratorExp)) for c in ast.walk(n.elt))):
            raise ValueError("Разрешён один проход по values")
        if isinstance(n, ast.comprehension) and (not isinstance(n.iter, ast.Name) or n.iter.id != "values"
                or not isinstance(n.target, ast.Name) or n.ifs):
            raise ValueError("Итерировать можно только по входному ряду values")
    if sum(isinstance(n,ast.For) for n in tree.body) > 1:
        raise ValueError("Разрешён один цикл for x in values.")
    dependent = {"values"}
    grounded = {"values"}
    scope = {"__builtins__": {}, **FUNCTIONS, "values": tuple(values), "decimal_literal": Decimal, "checked_op": arithmetic}
    programs, observed = {}, {}

    def number_expression(expr):
        if expr not in programs:
            arithmetic_tree = NumericExpressions().visit(deepcopy(expr))
            programs[expr] = compile(ast.fix_missing_locations(ast.Expression(arithmetic_tree)), "<analysis>", "eval")
        return eval(programs[expr], scope)

    def test_choice(test):
        left, right = number_expression(test.left), number_expression(test.comparators[0])
        if type(left) not in (int, float, Decimal) or type(right) not in (int, float, Decimal):
            raise ValueError(f"Строка {test.lineno}: условие сравнивает два числа")
        a, b = _numbers([left,right])
        return COMPARISONS[type(test.ops[0]).__name__](Decimal(a),Decimal(b))

    def uses(expr, names):
        return any(isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and n.id in names for n in ast.walk(expr))

    def execute(block, control=False, grounded_control=False):
        for stmt in block:
            try:
                if isinstance(stmt, ast.If):
                    condition = control or uses(stmt.test, dependent)
                    confirmed = grounded_control or _grounded(stmt.test, grounded)
                    execute(stmt.body if test_choice(stmt.test) else stmt.orelse, condition, confirmed)
                    # Keeping an earlier value when a conditional write is skipped
                    # also depends on the condition. Never introduce an undefined name.
                    written = {n.id for n in ast.walk(stmt) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
                    if condition:
                        dependent.update(written.intersection(scope))
                    if confirmed:
                        grounded.update(written.intersection(scope))
                    continue
                if isinstance(stmt, ast.For):
                    variable = stmt.target.id
                    for value in values:
                        scope[variable] = value
                        dependent.add(variable)
                        grounded.add(variable)
                        execute(stmt.body, control, grounded_control)
                    continue
                if not isinstance(stmt,(ast.Assign,ast.AugAssign)):
                    raise ValueError("Используйте присваивания и итоговый result")
                augmented = isinstance(stmt,ast.AugAssign)
                name = stmt.target.id if augmented else stmt.targets[0].id
                expr = stmt.value
                from_condition, grounded_condition = control, grounded_control
                while isinstance(expr,ast.IfExp):
                    from_condition |= uses(expr.test, dependent)
                    grounded_condition |= _grounded(expr.test, grounded)
                    expr = expr.body if test_choice(expr.test) else expr.orelse
                value = number_expression(expr)
                if augmented:
                    if name not in scope:
                        raise ValueError(f"Переменная {name} ещё не задана")
                    value = arithmetic(type(stmt.op).__name__, scope[name], value)
                is_dependent = from_condition or uses(expr, dependent) or (augmented and name in dependent)
                is_grounded = grounded_condition or _grounded(expr, grounded) or (augmented and name in grounded)
                scope[name] = value
                if is_dependent:
                    dependent.add(name)
                else:
                    dependent.discard(name)
                if is_grounded:
                    grounded.add(name)
                else:
                    grounded.discard(name)
                if cells is not None:
                    try:
                        observed[stmt] = {"line":stmt.lineno,"name":name,"values":_numbers(value)}
                    except ValueError:
                        observed.pop(stmt, None)
            except (NameError, TypeError, IndexError, ArithmeticError) as exc:
                raise ValueError(f"Строка {stmt.lineno}: {exc}. Доступно входных значений: {len(values)}, индексы 0–{len(values)-1}.") from exc

    execute(tree.body)
    if "result" not in dependent:
        raise ValueError("Результат должен зависеть от входных значений")
    if cells is not None:
        cells.extend(observed.values())
    if plot is not None:
        field = "chart_values" if "chart_values" in scope else "result"
        if field not in grounded:
            raise ValueError(f"Каждая точка {field} должна вычисляться из проверенных values")
        if field == "chart_values" and not isinstance(scope[field], (tuple, list)):
            raise ValueError("Для chart_values передайте ряд значений")
        plot.update(values=_numbers(scope[field]), separate=field=="chart_values", inputs=scope[field] is scope["values"])
    return _numbers(scope["result"])


def _numbers(value):
    items = value if isinstance(value, (list, tuple)) else [value]
    if not 1 <= len(items) <= 32:
        raise ValueError("Результат должен содержать от 1 до 32 значений")
    nums = []
    for item in items:
        if type(item) not in (int, Decimal, float):
            raise ValueError("Результат должен содержать числа")
        number = Decimal(str(item))
        if not number.is_finite() or (number and abs(number.adjusted()) > 60):
            raise ValueError("Получено число за допустимыми пределами")
        nums.append(format(number, "f"))
    return nums


def draw(kind, labels, values, title, unit):
    if kind not in ("bar", "line") or len(values) != len(labels):
        raise ValueError("Для графика нужен результат той же длины, что и подписи")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    plt.rcParams["text.parse_math"] = False
    displayed = [textwrap.fill(label, width=30 if kind == "bar" else 20) for label in labels]
    lines = [text.count("\n")+1 for text in displayed]
    vertical = kind == "line" and (len(labels) > 8 or max(map(len, labels)) > 18)
    if kind == "bar":
        size = (7, max(3.4, .9 + .20 * sum(lines) + .12 * len(lines)))
    elif vertical:
        # A rotated tick uses its line count as horizontal space. Reserve room
        # even when adjacent categories both have several lines of text.
        size = (max(7, 1.2 + len(lines)*(.16 + .18*max(lines))), 5.3)
    else:
        size = (max(7, 1.2 + len(labels) * max(map(len,labels)) * .074), 4)
    fig, ax = plt.subplots(figsize=size,
                           layout="constrained", facecolor="#fffdf9")
    ax.set_facecolor("#fffdf9")
    data = list(map(float, values))
    if kind == "bar":
        ax.barh(range(len(labels)), data, color="#957451")
        ax.set_yticks(range(len(labels)), displayed, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel(unit)
    else:
        ax.plot(range(len(labels)), data, marker="o", color="#896444")
        ax.set_xticks(range(len(labels)), displayed, rotation=90 if vertical else 30,
                      ha="center" if vertical else "right", fontsize=9)
        ax.set_ylabel(unit)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, loc="left", wrap=True)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main(req):
    values = [Decimal(x) for x in req["values"]]
    if not 1 <= len(values) <= 32:
        raise ValueError("Превышен размер набора")
    cells = []
    plot = {} if req["chart"] != "none" else None
    result = evaluate(req["code"], values, cells, plot=plot)
    if req["chart"] == "line" and len(plot["values"]) < 2:
        raise ValueError("Для линии нужны минимум две точки. Для временного ряда передайте chart_values и chart_unit отдельно от итогового result.")
    labels = req.get("result_labels") or (req["labels"] if len(result)==len(values) else [])
    if labels and (len(labels)!=len(result) or not all(isinstance(s,str) and 0<len(s.strip())<=80 for s in labels)):
        raise ValueError(f"Результатов {len(result)}; передайте столько же непустых подписей в result_labels.")
    reply = {"values": result, "cells": cells,"labels":labels}
    if plot is not None:
        unit = req.get("chart_unit")
        chart_labels = req.get("chart_labels")
        if plot["separate"]:
            if not isinstance(unit, str):
                raise ValueError("Укажите в chart_unit единицу измерения ряда chart_values")
            if not chart_labels and plot["inputs"]:
                chart_labels = req["labels"]
        else:
            if unit is not None and unit != req["unit"]:
                raise ValueError("Для графика в другой единице вычислите отдельный ряд chart_values")
            unit = req["unit"]
            chart_labels = chart_labels or labels
        if not chart_labels or len(chart_labels) != len(plot["values"]) or not all(
                isinstance(s, str) and 0 < len(s.strip()) <= 80 for s in chart_labels):
            raise ValueError("Укажите по одной подписи chart_labels на каждую точку графика. Для графика по result можно использовать result_labels.")
        reply.update(chart_values=plot["values"], chart_labels=chart_labels, chart_unit=unit,
                     png=draw(req["chart"], chart_labels, plot["values"], req["title"], unit))
    return reply


if __name__ == "__main__":
    try:
        print(json.dumps(main(json.load(sys.stdin))))
    except (ArithmeticError, KeyError, SyntaxError, NameError, TypeError, IndexError, ValueError) as exc:
        print(json.dumps({"error": str(exc)[:320]}))
