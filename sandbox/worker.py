"""Evaluate bounded numerical Python and draw a chart from the returned series."""
import ast
import base64
from decimal import Decimal
from io import BytesIO
import json
import operator
import re
import statistics
import sys

FUNCTIONS = {"sum": sum, "min": min, "max": max, "len": len, "round": round, "abs": abs,
             "mean": statistics.mean, "median": statistics.median}
ALLOWED = (ast.Module, ast.Assign, ast.Expr, ast.Name, ast.Load, ast.Store, ast.Constant, ast.List,
           ast.Tuple, ast.Subscript, ast.Slice, ast.ListComp, ast.comprehension, ast.Call,
           ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd)


OPERATIONS = {"Add": operator.add, "Sub": operator.sub, "Mult": operator.mul, "Div": operator.truediv}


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


def evaluate(code, values, cells=None):
    tree = ast.parse(code)
    if not tree.body or len(tree.body) > 10 or len(list(ast.walk(tree))) > 140:
        raise ValueError("Нужна короткая программа с результатом в result")
    if isinstance(tree.body[-1], ast.Expr):
        expression = tree.body[-1]
        tree.body[-1] = ast.copy_location(ast.Assign([ast.Name("result", ast.Store())], expression.value), expression)
    for n in ast.walk(tree):
        if not isinstance(n, ALLOWED):
            raise ValueError("Этот синтаксис недоступен в числовой песочнице")
        if isinstance(n, ast.Constant) and (type(n.value) not in (int, float) or abs(n.value) > 10000):
            raise ValueError("Используйте числа документа через values")
        if isinstance(n, ast.Name) and not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]{0,31}", n.id):
            raise ValueError("Используйте простые имена переменных")
        if isinstance(n, ast.Assign) and (len(n.targets) != 1 or not isinstance(n.targets[0], ast.Name)
                or n.targets[0].id in {*FUNCTIONS, "values", "checked_op", "decimal_literal"}):
            raise ValueError("Можно присваивать только числовым переменным")
        if isinstance(n, ast.Call) and (not isinstance(n.func, ast.Name) or n.func.id not in FUNCTIONS or n.keywords):
            raise ValueError("Доступны sum, min, max, mean, median, len, round, abs")
        if isinstance(n, ast.ListComp) and (len(n.generators) != 1 or
                any(isinstance(c, ast.ListComp) for c in ast.walk(n.elt))):
            raise ValueError("Разрешён один проход по values")
        if isinstance(n, ast.comprehension) and (not isinstance(n.iter, ast.Name) or n.iter.id != "values"
                or not isinstance(n.target, ast.Name) or n.ifs):
            raise ValueError("Итерировать можно только по входному ряду values")
    dependent = {"values"}
    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign):
            raise ValueError("Используйте присваивания и итоговый result")
        uses_inputs = any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in dependent
                          for n in ast.walk(stmt.value))
        if uses_inputs:
            dependent.add(stmt.targets[0].id)
        else:
            dependent.discard(stmt.targets[0].id)
    if "result" not in dependent:
        raise ValueError("Результат должен зависеть от входных значений")
    scope = {"__builtins__": {}, **FUNCTIONS, "values": tuple(values), "decimal_literal": Decimal, "checked_op": arithmetic}
    for stmt in ast.fix_missing_locations(NumericExpressions().visit(tree)).body:
        exec(compile(ast.Module([stmt], []), "<analysis>", "exec"), scope)
        name = stmt.targets[0].id
        if cells is not None:
            try:
                values_at_line = _numbers(scope[name])
            except ValueError:
                continue
            cells.append({"line": stmt.lineno, "name": name, "values": values_at_line})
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
    fig, ax = plt.subplots(figsize=(7, max(3.4, .35 * len(labels)) if kind == "bar" else 4),
                           layout="constrained", facecolor="#fffdf9")
    ax.set_facecolor("#fffdf9")
    data = list(map(float, values))
    if kind == "bar":
        ax.barh(range(len(labels)), data, color="#957451")
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_xlabel(unit)
    else:
        ax.plot(range(len(labels)), data, marker="o", color="#896444")
        ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
        ax.set_ylabel(unit)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, loc="left", wrap=True)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main(req):
    values = [Decimal(x) for x in req["values"]]
    if not 1 <= len(values) <= 32 or len(req["code"]) > 1400:
        raise ValueError("Превышен размер набора")
    cells = []
    result = evaluate(req["code"], values, cells)
    reply = {"values": result, "cells": cells}
    if req["chart"] != "none":
        reply["png"] = draw(req["chart"], req["labels"], result, req["title"], req["unit"])
    return reply


if __name__ == "__main__":
    try:
        print(json.dumps(main(json.load(sys.stdin))))
    except (ArithmeticError, KeyError, SyntaxError, NameError, TypeError, IndexError, ValueError) as exc:
        print(json.dumps({"error": str(exc)[:320]}))
