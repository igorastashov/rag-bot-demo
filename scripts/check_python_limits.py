"""Verify long, bounded arithmetic and the actual tick geometry of exported PNGs."""
import ast
import base64
from unittest.mock import patch

from matplotlib.figure import Figure
from sandbox import worker


def grouped_program():
    # Each station has three measurements. Calculate the change per station.
    code = []
    outputs = []
    for i in range(8):
        baseline = f"baseline_measurement_{i}"
        latest = f"latest_measurement_{i}"
        change = f"change_after_calibration_{i}"
        code.extend([f"{baseline} = values[{3*i}]",
                     f"{latest} = mean(values[{3*i+1}:{3*i+3}])",
                     f"{change} = {latest} - {baseline}"])
        outputs.append(change)
    return "\n".join([*code, "result = [" + ", ".join(outputs) + "]"])


def check_distinct_series():
    measured = ["12", "19", "15", "21"]
    periods = ["Утро", "Полдень", "Вечер", "Ночь"]
    data = {"code":"chart_values = values\nresult = (values[-1]-values[0])/values[0]*100",
            "values":measured, "labels":periods, "result_labels":["Прирост"],
            "title":"Объём по сменам", "chart":"line", "chart_unit":"л", "unit":"%"}
    save = Figure.savefig

    def check_line(fig, output, **options):
        ax = fig.axes[0]
        assert ax.lines[0].get_ydata().tolist() == [12,19,15,21]
        assert [t.get_text() for t in ax.get_xticklabels()] == periods and ax.get_ylabel()=="л"
        return save(fig, output, **options)

    with patch.object(Figure, "savefig", check_line):
        reply = worker.main(data)
    assert reply["labels"] == ["Прирост"] and reply["values"] == ["75.00"]
    assert (reply["chart_values"],reply["chart_labels"],reply["chart_unit"]) == (measured,periods,"л")
    assert reply["cells"][0]["name"] == "chart_values" and reply["cells"][0]["values"] == measured
    transformed = {**data, "code":"chart_values = [values[0], values[-1]]\nresult = sum(values)",
                   "chart_labels":["Старт","Финиш"]}
    selected = worker.main(transformed)
    assert selected["chart_values"] == ["12","21"] and selected["chart_labels"] == ["Старт","Финиш"]
    invalid = [
        ({**data, "code":"result = (values[-1]-values[0])/values[0]*100", "chart_unit":"%"}, "две точки"),
        ({**data, "chart_unit":None}, "chart_unit"),
        ({**data, "chart_labels":["Старт"]}, "подписи"),
        ({**transformed, "chart_labels":[]}, "подписи"),
        ({**data, "code":"result = sum(values)\nchart_values = [12,19,15,21]"}, "проверенных values"),
        ({**data, "code":"result = sum(values)\nchart_values = [values[0], 1, values[2], values[3]]"}, "проверенных values"),
        ({**data, "code":"result = sum(values)\nchart_values = [1 for x in values]"}, "проверенных values"),
    ]
    for request,message in invalid:
        try:
            worker.main(request)
        except ValueError as exc:
            assert message in str(exc), exc
        else:
            raise AssertionError(message)


def check():
    check_distinct_series()
    indexed = {"values":[str(i) for i in range(32)], "labels":[], "chart":"none"}
    for code,expected in [("result = argmax(values)","31"), ("result = argmin(values)","0"),
                          ("result = argmin([values[5],values[3],values[3]])","1")]:
        assert worker.main({**indexed,"code":code})["values"] == [expected]
    for arg in ("values[:0]", "values[0]", "[" + ",".join(["values[0]"]*33) + "]"):
        try:
            worker.main({**indexed,"code":f"result = argmax({arg})"})
        except ValueError as exc:
            assert "от 1 до 32" in str(exc), exc
        else:
            raise AssertionError(arg)
    # Only the chosen assignment executes. Data may control a numeric category
    # even when the category itself is represented by a zero or one.
    for code,expected in [
        ("if values[0] < values[1]:\n    result=1\nelse:\n    result=values[0]/0","1"),
        ("result = 1 if values[0] > values[1] else 0","0"),
        ("result=0\nif values[0] > values[1]:\n    result=values[2]","0"),
        ("result = values[2] if 0 < 1 else values[0]/0","2"),
        ("pick=0\nif values[0] < values[1]:\n    pick += values[2]\nresult=pick","2")]:
        assert worker.main({**indexed,"code":code})["values"] == [expected]
    invalid_choices = [
        ("result = 0 if 0 < 1 else values[0]", "зависеть"),
        ("if 2 < 1:\n    result=values[0]\nelse:\n    result=0", "зависеть"),
        ("if values == values:\n    result=values[0]", "два числа"),
        ("if values[0] < values[1] < values[2]:\n    result=values[0]", "два числа"),
        ("if values[0] < values[1]:\n    for x in values:\n        result=x", "без циклов"),
        ("if values[0] > values[1]:\n    values=0\nelse:\n    result=values[0]", "присваивать"),
        ("if values[0] < values[1]:\n    result=values[0]\nelse:\n"+"    result=values[1]\n"*40, "40"),
    ]
    for code,error in invalid_choices:
        try:
            worker.main({**indexed,"code":code})
        except ValueError as exc:
            assert error in str(exc), exc
        else:
            raise AssertionError(code)
    code = grouped_program()
    labels = [f"Измерительная станция {i+1}, изменение после повторной калибровки" for i in range(8)]
    data = {"code":code, "values":[str(n) for n in range(24)], "labels":[str(i) for i in range(24)],
            "result_labels":labels, "title":"Повторные измерения", "unit":"мкм", "chart":"bar"}
    assert 1400 < len(code) < 4096 and 140 < len(list(ast.walk(ast.parse(code)))) < 550
    expected_cells = [n.targets[0].id for n in ast.parse(code).body]
    original_save = Figure.savefig

    def checked_save(fig, output, **options):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        axis = fig.axes[0]
        ticks = axis.get_yticklabels() if data["chart"] == "bar" else axis.get_xticklabels()
        names = ["".join(t.get_text().split()) for t in ticks]
        assert names == ["".join(label.split()) for label in data["result_labels"]]
        boxes = [t.get_window_extent(renderer) for t in ticks]
        for i,box in enumerate(boxes):
            assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.x1 and box.y1 <= fig.bbox.y1
            assert not any(box.overlaps(other) for other in boxes[i+1:]), (i, names)
        return original_save(fig, output, **options)

    with patch.object(Figure, "savefig", checked_save):
        for kind in ("bar", "line"):
            data["chart"] = kind
            reply = worker.main(data)
            assert reply["labels"] == labels and reply["values"] == ["1.5"]*8
            assert [c["name"] for c in reply["cells"]] == expected_cells
            assert reply["cells"][-1]["values"] == reply["values"]
            assert base64.b64decode(reply["png"]).startswith(b"\x89PNG")
        dense_labels = [f"Измерительная станция номер {n+1}. " + "X"*47 for n in range(32)]
        data.update(code="result = values", values=[str(i) for i in range(32)], result_labels=dense_labels)
        for kind in ("bar", "line"):
            data["chart"] = kind
            reply = worker.main(data)
            assert reply["labels"] == dense_labels and len(reply["png"]) < 900_000

    limit = worker.MAX_ASSIGNMENTS
    line = "sample = values[0]\n"
    run = lambda text: worker.main({**data, "code":text, "chart":"none", "result_labels":[]})
    assert len(run(line*(limit-1) + "result = sample")["cells"]) == limit
    assert run(("result = values[0]").ljust(worker.CODE_CHARS))["values"] == ["0"]
    rejected = [(line*limit + "result = sample", str(limit)), ("result = values[0]".ljust(worker.CODE_CHARS+1), "4096"),
                ("result = " + "+".join(["values[0]"]*100), str(worker.MAX_AST_NODES)),
                ("result = 0\nfor a in values:\n    for b in values:\n        result += a*b", "for"),
                ("result = 0\nfor a in values:\n    result += sum(b for b in values)", "for")]
    for invalid,message in rejected:
        try:
            run(invalid)
        except ValueError as exc:
            assert message in str(exc), exc
        else:
            raise AssertionError(message)
    print(f"{len(code)} characters, {len(expected_cells)} cells, both PNG layouts and enforced limits: OK")


if __name__ == "__main__":
    check()
