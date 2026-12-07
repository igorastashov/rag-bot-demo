"""Bind a reported calculation to the printed operands of its executed tools."""
import re
from decimal import Decimal, InvalidOperation, localcontext

from .agent_tools import _NUMBERS, numeric
from .citations import _literal


_RESULT = re.compile(r"\[([CP]\d+)\]")
_LINK = re.compile(r"\[(\d+)\]")


def _operand_quotes(op, sources):
    n = int(op["ref"][1:])
    if not 1 <= n <= len(sources):
        raise ValueError("Исходный операнд указывает на неизвестный источник.")
    src = sources[n - 1]
    fields = ("layout", "table") if src.get("kind") == "page" else ("text",)
    if op.get("doc_id", src["document_id"]) != src["document_id"]:
        raise ValueError("Документ операнда разошёлся с реестром.")
    quote = op["quote"]
    # Proof is produced by the calculator, not taken from the final draft.
    # Confirm the complete printed token (including sign and grouping).
    if "field" in op:
        field, a, b = op["field"], op["start"], op["stop"]
        text = src.get(field) or ""
        if field not in fields or not (0 <= a < b <= len(text)) or text[a:b] != quote:
            raise ValueError("Разметка операнда расходится с оригиналом.")
    else:
        # Older tool records have no offsets. Accept only a unique literal.
        matches = [(field, match) for field in fields
                   if (match := _literal(quote, src.get(field) or "")) is not None]
        if len(matches) != 1:
            raise ValueError("Цитату операнда не удалось однозначно привязать к оригиналу.")
        field, match = matches[0]
        a, b = match.span()
        quote = match.group()
    if not any(a <= m.start() and m.end() <= b and m[0] == op["value"]
               for m in _NUMBERS.finditer(src[field])):
        raise ValueError("Исходная цитата расчёта не содержит его напечатанного числа.")
    identity = {"source": n, "doc_id": src["document_id"], "page": src.get("page")}
    quotes = [{**identity, "field": field, "start": a, "stop": b, "quote": quote}]
    for key in ("scale_quote", "column_quote", "context_quote"):
        header = op.get(key)
        if not header:
            continue
        hfield, start, stop = header["field"], header["start"], header["stop"]
        body = src.get(hfield) or ""
        if (hfield not in fields or not 0 <= start < stop <= len(body)
                or body[start:stop] != header["quote"] or header.get("doc_id",src["document_id"]) != src["document_id"]):
            raise ValueError("Разметка заголовка операнда расходится с оригиналом.")
        if not any(other["field"] == hfield and other["start"] <= start and stop <= other["stop"] for other in quotes):
            quotes.append({**identity, "field":hfield, "start":start, "stop":stop, "quote":header["quote"]})
    return quotes


def _printed_values(text):
    text = _LINK.sub("", _RESULT.sub("", text))
    values = []
    for token in _NUMBERS.findall(text):
        try:
            values.append(numeric(token))
        except ValueError:
            continue
    return values


def _matches(result, printed):
    for raw in result.get("values", [result.get("value")]):
        try:
            value = Decimal(str(raw))
            for candidate in printed:
                # The answer may round a result to the displayed precision.
                with localcontext() as ctx:
                    ctx.prec = max(40, len(value.as_tuple().digits) + len(candidate.as_tuple().digits))
                    if value == candidate or value.quantize(Decimal(1).scaleb(candidate.as_tuple().exponent)) == candidate:
                        return True
        except InvalidOperation:
            continue
    return False


def _outputs(calculations, analyses):
    return {**calculations, **{f"P{i}": value for i, value in enumerate(analyses, 1)}}


def _lineage(ref, outputs):
    result = outputs.get(ref)
    if result is None:
        raise ValueError(f"Выполненный расчёт {ref} отсутствует.")
    leaves, dependencies = [], {ref}
    for op in result["operands"]:
        if op["ref"] == "Q":
            continue
        if re.fullmatch(r"S[1-9]\d*", op["ref"]):
            leaves.append(op)
        else:
            child, nested = _lineage(op["ref"], outputs)
            leaves.extend(child)
            dependencies.update(nested)
    return leaves, dependencies


def result_quotes(ref, sources, calculations, analyses):
    """Verified document passages used by one successful arithmetic or Python tool."""
    leaves, _ = _lineage(ref, _outputs(calculations, analyses))
    quotes = []
    for op in leaves:
        for quote in _operand_quotes(op, sources):
            if quote not in quotes:
                quotes.append(quote)
    return quotes


def link_results(answer, draft_citations, sources, calculations, analyses, *, plot=False):
    """Return display links, exact input quotes and only the operations they support."""
    outputs = _outputs(calculations, analyses)
    if not outputs and not _RESULT.search(answer):
        return answer, [], {}, []
    used, verified = {}, {}

    def attach(ref):
        leaves, deps = _lineage(ref, outputs)
        if any(outputs[k].get("recheck_source") is not None for k in deps):
            raise ValueError("Исходные строки этого расчёта отклонены. Укажите результат с исправленными данными.")
        used.update((k, outputs[k]) for k in deps)
        numbers = []
        for op in leaves:
            for quote in _operand_quotes(op, sources):
                key = (quote["source"], quote["field"], quote["start"], quote["stop"])
                verified[key] = quote
                if quote["source"] not in numbers:
                    numbers.append(quote["source"])
        return numbers

    declared = {cite.source for cite in draft_citations}
    lines = []
    segments = re.split(r"(?<=[!?;])(?=[ \t]+[^\s\[])|(?<=\.)(?=[ \t]+[A-ZА-ЯЁ][a-zа-яё])|(?<=\n)", answer)
    for line in segments:
        markers = _RESULT.findall(line)
        printed = _printed_values(line)
        if markers:
            def replace(match):
                ref = match[1]
                result = outputs.get(ref)
                before_marker = _printed_values(line[:match.start()])
                if result is None or not (_matches(result, before_marker) or (plot and result.get("png"))):
                    raise ValueError(f"Значение в ответе не совпадает с результатом {ref}.")
                return "".join(f"[{n}]" for n in attach(ref))
            lines.append(_RESULT.sub(replace, line))
            continue
        # Compatibility with drafts citing source numbers directly. An equal
        # number alone is insufficient: require an existing input reference.
        linked = {int(n) for n in _LINK.findall(line)}
        available = linked or (declared if len(segments) == 1 else set())
        matches = []
        for ref, result in outputs.items():
            if result.get("recheck_source") is not None or not _matches(result, printed):
                continue
            leaves, _ = _lineage(ref, outputs)
            inputs = {int(op["ref"][1:]) for op in leaves}
            if inputs & available:
                matches.append(ref)
        # Multiple results on one line are fine when their displayed numbers
        # distinguish them. Coinciding trials require explicit result IDs.
        for ref in matches:
            if any(other != ref and any(_matches(outputs[ref], [val]) and _matches(outputs[other], [val])
                                        for val in printed) for other in matches):
                raise ValueError("Несколько расчётов дают одно число. Укажите [C…] или [P…] у результата.")
            numbers = attach(ref)
            missing = [n for n in numbers if n not in linked]
            if missing:
                content = line.rstrip()
                line = content + " " + "".join(f"[{n}]" for n in missing) + line[len(content):]
                linked.update(missing)
        lines.append(line)
    answer = "".join(lines)
    if plot and not any(k.startswith("P") and v.get("png") and not v.get("plot_rejected") and not v.get("review_feedback") for k,v in used.items()):
        charts = [key for key, result in outputs.items() if key.startswith("P") and result.get("png")
                  and not result.get("plot_rejected") and not result.get("review_feedback")]
        if len(charts) == 1:
            numbers = attach(charts[0])
            missing = [n for n in numbers if f"[{n}]" not in answer]
            if missing:
                answer += " " + "".join(f"[{n}]" for n in missing)
        elif charts:
            raise ValueError("Укажите [P…] у графика, который отвечает на вопрос.")
    answer = re.sub(r"(?:\[\d+\]){2,}", lambda m: "".join(dict.fromkeys(re.findall(r"\[\d+\]", m[0]))), answer)
    return (answer, list(verified.values()), {k:v for k,v in calculations.items() if k in used},
            [v for i,v in enumerate(analyses, 1) if f"P{i}" in used])
