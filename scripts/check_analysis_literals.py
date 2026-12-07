"""Verify that numerical Python cannot introduce an unmeasured input."""
from unittest.mock import patch

from app.agent_tools import PythonAnalysis
from app.analysis_client import UnsourcedNumber, _literal_inputs, analyze


def check():
    rows = [{"ref":"S1","quote":"Уровень воды 318 мм."},{"ref":"S2","quote":"Высота ворот 35 мм."},
            {"ref":"Q","quote":"используй поправку −7,25 мм"}]
    inputs = ["318","35","-7.25"]
    def checked(code, question="", unit="мм"):
        evidence = [r.copy() for r in rows]
        _literal_inputs(code,inputs,evidence,question,unit)
        return evidence
    for code in ("result = values[0] / 1.129","result = values[0] / 1.373","result = values[0] / 1129e-3",
                 "result = values[argmax([values[0], 903, 86])]",
                 "rate = 37.3\nresult = values[1] / (1 + rate / 100)",
                 "rate = 100\nresult = values[0] + rate",
                 "result = values[1] + 100","result = values[1] * 0.1","result = values[0] - 4",
                 "result = 7.25 + values[1]"):
        try:
            checked(code)
        except UnsourcedNumber:
            continue
        raise AssertionError(code)
    for code in ("result = round(sum(values[0:3:2]), -2)", "result = values[8 - 7]",
                 "result = (values[0]+values[1]+values[2])/3",
                 "result = (1+values[1]/100)*values[0]",
                 "half = sum(v / 2 for v in values)\nresult = half",
                 "milli = 1000\nresult = values[0] / milli", "result = values[0] * (1 / 1000)",
                 "result = values[0] / 1000"):
        checked(code,"Вырази в метрах и процентах.","м")
    evidence=checked("result = values[0] - (-7.25)")
    assert evidence[2]["code_literals"] == [{"line":1, "value":"-7.25"}]
    assert not any("code_literals" in row for row in evidence[:2])
    checked("result = values[0] / 1000","Пересчитай показания из кВт в МВт.","МВт")
    checked("result = values[0] / 25.4","Какова длина в дюймах?","дюймы")
    checked("result = values[argmax(values[:2])]")
    for code in ("if values[0] > values[1]:\n    position = 2\nresult = values[position]",
                 "position = 2 if values[0] > values[1] else 0\nresult = values[position]",
                 "index = argmin(values)\ncopy = index\nresult = values[0] if copy == 2 else values[1]"):
        checked(code)
    for code in ("result = values[0] if values[0] > 2 else values[1]",
                 "position = values[0]\nresult = values[0] if position == 2 else values[1]",
                 "position = argmax(values)\nposition = values[0]\nresult = values[0] if position == 2 else values[1]",
                 "threshold = 1\nlimit = threshold\nresult = values[0] if values[1] > limit else values[2]",
                 "result = values[0] if values[1] <= 0 else values[2]"):
        try:
            checked(code)
        except UnsourcedNumber:
            pass
        else:
            raise AssertionError(code)
    assert checked("result = values[0] if values[0] > 35 else values[1]")[1]["code_literals"][0]["value"] == "35"
    for code in ("result = [v for v in values if v > 2]", "result = 1 if values else 2"):
        try:
            checked(code)
        except ValueError as exc:
            assert not isinstance(exc, UnsourcedNumber), exc
        else:
            raise AssertionError(code)
    try:
        _literal_inputs("result = values[0] * 13.75", ["13.75","13.75"], rows[:2], "", "")
    except UnsourcedNumber:
        pass
    else:
        raise AssertionError("Equal numbers from two different inputs require an explicit index.")
    # An unselected calibration coefficient is in the very same source.
    # Mere presence in the PDF, question, labels or code does not bind it.
    action=PythonAnalysis(points=[dict(ref="S1",value="318",quote="Уровень 318 мм.",label="Измерение")],
                          code="result = values[0] / 1.129",unit="мм",title="Оценка",chart="none")
    with patch("app.analysis_client.socket.socket",side_effect=AssertionError("Unverified code reached IPC")):
        try:
            analyze(action,[{"text":"Уровень 318 мм. Резервный коэффициент 1.129."}],{},"Сверь поправку 1.129")
        except UnsourcedNumber:
            pass
        else:
            raise AssertionError("Unverified literal reached numerical analysis.")
    print("Verified inputs and signed literals, indexes, rounding, relative change, means, conversions and independent ungrounded coefficients.")


if __name__=="__main__":
    check()
