"""Structured choices for the document agent and a citation-bound decimal calculator."""
from decimal import Decimal, DivisionByZero, InvalidOperation, localcontext
from functools import lru_cache
import operator
import re
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator, model_validator
from sgr_agent_core.next_step_tool import NextStepToolsBuilder

from .page_evidence import Region


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Search(Schema):
    """Find document passages using semantic and lexical retrieval."""
    tool_name: ClassVar[str] = "search"
    query: str = Field(min_length=1, max_length=700)


class ReadPage(Schema):
    """Read pixels and extract text from the specified original page or region."""
    tool_name: ClassVar[str] = "read_page"
    document: str = Field(description="Document alias D1, D2 etc.")
    page: int = Field(ge=1)
    region: Region
    focus: str = Field(min_length=1, max_length=700)


class Operand(Schema):
    ref: str = Field(description="S1 etc for a source, C1 etc for prior result, Q for a number in the user's question")
    quote: str = Field(min_length=1, max_length=320, description="Exact short quote with the operand as printed")
    value: str = Field(description="Exact printed numeric token, including grouping, sign or parentheses")


class MissingOperand(ValueError):
    """An operand needs a different or more complete source."""

    def __init__(self, operand):
        self.operand = operand
        super().__init__(f"Значение {operand.value} в {operand.ref} отсутствует либо неоднозначно. "
                         "Откройте исходную страницу с полной строкой или найдите другой фрагмент.")


class Calculate(Schema):
    """Compute from two source-linked operands. percent computes 100 * left / right."""
    tool_name: ClassVar[str] = "calculate"
    operation: Literal["add", "subtract", "multiply", "divide", "percent"]
    left: Operand
    right: Operand
    unit: str = Field(max_length=80, description="Unit of the result or %")


class CompareColumns(Schema):
    """Compare two printed headers (or two row labels in a ruled table) of an original PDF. Computes second minus first."""
    tool_name: ClassVar[str] = "compare_columns"
    document: str = Field(description="Document alias D1, D2 etc.")
    page: int = Field(ge=1, description="PDF page containing the table")
    first: str = Field(min_length=1,max_length=80,description="Exact printed starting point requested in the question. May be a row label or a column header.")
    second: str = Field(min_length=1,max_length=80,description="Exact printed endpoint requested in the question, on the same axis as first.")

    @model_validator(mode="after")
    def distinct_endpoints(self):
        if not self.first.strip() or not self.second.strip() or self.first.strip().casefold()==self.second.strip().casefold():
            raise ValueError("Укажите две разные подписи начального и конечного замеров. Наименование самого показателя их не заменяет.")
        return self


class ComparisonSelection(Schema):
    direction: Literal["keep","reverse","transpose"] = Field(description="Keep the two measured conditions from the tool if they match the question. Reverse only for opposite order. Transpose only when two distinct data rows are the requested endpoints.")
    endpoint_rows: list[int] = Field(max_length=2,description="For transpose only, the two distinct R numbers of the starting and ending measurements. Otherwise empty.")
    rows: list[int] = Field(max_length=100,description="IDs of all independent rows requested, including rows with missing values. Follow the relevant section across panels. Exclude subtotals and unrelated measures. Empty if unsure.")
    total: int | None = Field(description="Separate published total row ID for that same measure, if present")
    additive: bool = Field(description="True when the selected independent categories can be added in the same unit, even without a published total or with a missing measurement. Do not add percentages or nested categories.")
    covers_question: bool = Field(description="True only when this table, its individual changes, extrema, sums and reconciliation fully answer every part of the user's question in the requested format. False for another measure, an explanation, a missing section, or a requested chart.")

    def endpoints(self, action, evidence):
        if self.direction == "keep":
            return action.first, action.second
        if self.direction == "reverse":
            return action.second, action.first
        ids = self.endpoint_rows
        if len(set(ids))!=2 or any(i not in evidence for i in ids):
            raise ValueError("Для сравнения по строкам укажите две разные строки из таблицы.")
        return tuple(evidence[i]["quote"].rsplit(" | ",2)[0] for i in ids)


class DataPoint(Operand):
    label: str = Field(min_length=1, max_length=80, description="Category or reporting period for this value")


class PythonAnalysis(Schema):
    """Run local numerical Python over a cited series and optionally plot its result."""
    tool_name: ClassVar[str] = "python_analysis"
    points: list[DataPoint] = Field(min_length=1, max_length=32)
    code: str = Field(min_length=1, max_length=1400, description="Numeric assignments over values only; no imports, strings, loops or dicts. Index values directly. To compare adjacent pairs: result = [values[1]-values[0], values[3]-values[2]].")
    chart: Literal["none", "bar", "line"]
    title: str = Field(min_length=1, max_length=120)
    unit: str = Field(max_length=60)


class PlannedTask(Schema):
    task: str = Field(min_length=1, max_length=180)
    tool: Literal["search", "read_page", "compare_columns", "calculate", "python_analysis", "finish"]


class Plan(Schema):
    # Keep defaults for replayed plans. The live model must explicitly choose the
    # output contract, including an empty constraint for ordinary questions.
    @staticmethod
    def _format_schema(schema):
        required = schema.setdefault("required", [])
        required.extend(name for name in ("requested_format", "one_number_requested") if name not in required)

    model_config = ConfigDict(json_schema_extra=_format_schema)
    goal: str = Field(min_length=1, max_length=260, description="User-visible deliverable in Russian")
    requested_format: str = Field(default="", max_length=180,
        description="Copy the user's explicit constraint on the final answer's length or form. Empty if unspecified.")
    one_number_requested: bool = Field(default=False,
        description="True only if the user explicitly requests one numerical value, with optional unit and citations.")
    requirements: list[Literal["original_page", "computation", "plot"]] = Field(default_factory=list, max_length=3,
        description="User deliverables. original_page only for an explicitly requested inspection of the original. For unresolved visual evidence choose read_page as a task. computation for derived values, plot for a requested chart. Empty for a lookup.")
    review: Literal["initial", "ok", "feedback"]
    change: Literal["initial", "continue", "shorten", "extend", "replace"] = Field(description="How the remaining plan changed after the observation. Simply completing a planned step means continue.")
    finding: str = Field(max_length=280, description="Short observable result of the previous tool, or missing evidence. Empty on the first step.")
    remaining: list[PlannedTask] = Field(min_length=1, max_length=5, description="Ordered tasks in Russian and intended tools. The first task uses the tool selected in function.")

    @field_validator("finding", mode="before")
    @classmethod
    def shorten_caption(cls, value):
        # The caption is presentation text. Never truncate evidence or tool arguments.
        if isinstance(value, str) and len(value) > 280:
            return value[:279].rsplit(" ", 1)[0].rstrip() + "…"
        return value

    @model_validator(mode="after")
    def check_current_action(self):
        action = getattr(self, "function", None)
        if action and self.remaining[0].tool != action.tool_name:
            raise ValueError("Инструмент первого пункта плана должен совпадать с выбранным действием.")
        if any(task.tool == "finish" for task in self.remaining[:-1]):
            raise ValueError("Подготовка ответа завершает план.")
        return self


class Verdict(Schema):
    decision: Literal["ok", "feedback"]
    finding: str = Field(min_length=1, description="Brief reason. Put the specific issue and needed correction first.")


class ArithmeticVerdict(Verdict):
    reports_calculated_value: bool = Field(description="True when the answer gives a numerical result derived from operands. A quoted measurement alone, or a statement that the available measurements cannot determine a result, is false.")


class QuestionScope(Schema):
    is_follow_up: bool = Field(description="True only if the latest message depends on a subject or condition in the dialogue.")
    question: str = Field(min_length=1, max_length=1200, description="Standalone user question. Preserve the referenced subject and all unchanged conditions.")


class Fact(Schema):
    subject: str = Field(min_length=1, max_length=100)
    relation: str = Field(min_length=1, max_length=100)
    object: str = Field(min_length=1, max_length=120)
    source: int = Field(ge=1, description="Source number supporting this relation")


class Citation(Schema):
    doc_id: str = Field(pattern=r"^D[1-9]\d*$", description="Document alias from this tool result, e.g. D1")
    source: int = Field(ge=1)
    quote: str = Field(min_length=1, max_length=260, description="Verbatim evidence. For compare_columns results, copy the exact row or give its row ID R1 etc. The server resolves this to the printed cells.")


class SingleValue(Schema):
    value: str = Field(min_length=1, max_length=70, pattern=r"^[+−-]?[0-9][0-9 .,  '’]*$")
    unit: str = Field(max_length=45, description="Displayed measurement unit, empty for unitless values")


class Finish(Schema):
    """Deliver a cited answer, an explicit lack of evidence, or a clarifying question."""
    tool_name: ClassVar[str] = "finish"
    answer: str = Field(min_length=1, max_length=9500, description="Direct answer with inline source references. Match the requested format exactly. Include intermediate work only when the user asks for it.")
    facts: list[Fact] = Field(max_length=4, description="Up to four cited subject-relation-object triples from the answer. Empty if insufficient evidence.")
    citations: list[Citation] = Field(max_length=24, description="Verbatim evidence for each inline [N]. For an original page use the table or OCR/text layer. Empty only for missing evidence or a clarification.")
    confidence: Literal["high", "medium", "low"] = Field(description="Evidence strength for the answer. Low if evidence is missing.")
    answer_kind: Literal["answer", "insufficient_evidence", "clarification"] = Field(default="answer",
        description="Use answer for factual claims, including an explicit statement of absence found in a document. Use insufficient_evidence or clarification for a limitation or question with no unsupported claims.")
    single_value: SingleValue | None = Field(default=None,
        description="For a requested single numerical answer, give its verified value and unit here. Null for other formats or insufficient evidence.")


@lru_cache(maxsize=32)
def choice_schema(available, supported=()):
    plan = Plan
    if supported:
        task = create_model("PlannedAction", __base__=PlannedTask, tool=(Literal[supported], ...))
        plan = create_model("DocumentPlan", __base__=Plan,
                            remaining=(list[task], Plan.model_fields["remaining"]))
    return NextStepToolsBuilder.build_NextStepTools(list(available), base_reasoning_cls=plan)


def compact(s):
    return " ".join(s.replace("−", "-").split()).casefold()


# Spaces can group integer digits. A space following a fractional part
# separates two cells, even when the next cell begins with three digits.
_DIGITS = r"(?:\d{1,3}(?:[ \u00a0\u202f]\d{3}(?!\d))+|\d+)(?:[.,'’]\d+)*"
_NUMBERS = re.compile(rf"(?<!\d)(?:\([+−-]?{_DIGITS}\)|[+−-]?{_DIGITS})")


def _source_grouping(tokens):
    """Use the source's other printed numbers to disambiguate a single grouping mark."""
    supported = set()
    for group, decimal in ((",", "."), (".", ",")):
        g, d = re.escape(group), re.escape(decimal)
        grouped = rf"\d{{1,3}}(?:{g}\d{{3}})+"
        if (any(re.fullmatch(grouped + d + r"\d+", t) or
                (t.count(group) > 1 and re.fullmatch(grouped, t)) for t in tokens)
            or (sum(bool(re.fullmatch(grouped, t)) for t in tokens) >= 2
                and any(re.fullmatch(r"\d+" + d + r"\d{1,2}", t) for t in tokens)
                and not any(re.fullmatch(r"\d+" + g + r"\d{1,2}", t) for t in tokens))):
            supported.add(group)
    return supported.pop() if len(supported) == 1 else None


def numeric(token, *, grouping=None):
    raw = compact(token)
    accounting = raw.startswith("(") and raw.endswith(")")
    if accounting:
        raw = raw[1:-1].strip()
    raw = re.sub(r"^([+-])\s+", r"\1", raw)
    invalid = "Число не распознано. Скопируйте его из строки источника."
    if len(raw) > 35 or not raw:
        raise ValueError(invalid)
    sign = "-" if raw.startswith("-") or accounting else ""
    raw = (raw[1:] if raw[0] in "+-" else raw).replace("’", "'")
    if not re.fullmatch(r"\d+(?:[ .,']\d+)*", raw):
        raise ValueError(invalid)
    punctuation = [c for c in raw if c in ".,"]
    decimal = None
    if punctuation:
        last = punctuation[-1]
        if len(set(punctuation)) == 2 or " " in raw or "'" in raw:
            decimal = last
        elif len(punctuation) == 1 and not (
                grouping == last and re.fullmatch(r"\d{1,3}[.,]\d{3}", raw)):
            if last == "," and grouping is None and re.fullmatch(r"\d{1,3},\d{3}", raw):
                raise ValueError("Неоднозначный разделитель тысяч. Используйте строку с однозначной записью числа.")
            decimal = last
    integer, fraction = raw, ""
    if decimal:
        integer, fraction = raw.rsplit(decimal, 1)
        if decimal in integer or not fraction.isdecimal():
            raise ValueError(invalid)
    if not integer.isdecimal():
        if not re.fullmatch(r"\d{1,3}([ .,'])\d{3}(?:\1\d{3})*", integer):
            raise ValueError(invalid)
        integer = re.sub(r"\D", "", integer)
    return Decimal(sign + integer + ("." + fraction if fraction else ""))


def _operand(op, sources, calculations, question):
    if op.ref == "Q":
        body = question
    elif op.ref in calculations:
        body = calculations[op.ref]["value"]
        if compact(op.value) != compact(body):
            raise ValueError("Число не совпадает с результатом предыдущего расчёта")
    elif re.fullmatch(r"S[1-9]\d*", op.ref) and int(op.ref[1:]) <= len(sources):
        src = sources[int(op.ref[1:]) - 1]
        body = src.get("layout", src["text"])
    else:
        raise ValueError("Неизвестная ссылка на операнд")
    # Tokenize first. A prefix of a grouped amount must never become an operand.
    tokens = list(_NUMBERS.finditer(body))
    grouping = _source_grouping([m[0].strip("()+−-") for m in tokens])
    target = numeric(op.value, grouping=grouping)
    matches = []
    for m in tokens:
        try:
            if numeric(m[0], grouping=grouping) == target:
                matches.append(m)
        except ValueError:
            continue
    rows = []
    for m in matches:
        start = body.rfind("\n", 0, m.start()) + 1
        end = body.find("\n", m.end())
        rows.append((m, start, len(body) if end < 0 else end))
    quote = compact(op.quote)
    exact = [(m, start, end) for m, start, end in rows if quote in compact(body[start:end])]
    if len({(start, end) for _, start, end in exact}) == 1:
        m, start, end = exact[0]
    elif quote in compact(body):
        # PDF prose often wraps in the middle of a sentence. Bind the printed
        # token to the actual quote span, never to the neighbouring line.
        pattern = r"\s+".join(re.escape(word) for word in quote.split())
        found = [(m, excerpt) for excerpt in re.finditer(pattern, body.replace("−", "-"), re.I)
                 for m in matches if excerpt.start() <= m.start() and m.end() <= excerpt.end()]
        if len(found) != 1:
            raise MissingOperand(op)
        m, excerpt = found[0]
        return target, {"ref": op.ref, "value": m[0], "quote": body[excerpt.start():excerpt.end()]}
    elif len(rows) == 1:
        # A paraphrased caption can resolve to a unique printed number. Keep
        # the actual source line so its label and period remain inspectable.
        m, start, end = rows[0]
    else:
        raise MissingOperand(op)
    start = max(start, m.end()-320, min(m.start()-140, end-320))
    return target, {"ref": op.ref, "value": m[0], "quote": body[start:min(end, start+320)].strip()}


def operand_sources(ref, calculations):
    if ref.startswith("S"):
        return [int(ref[1:])]
    return [n for op in calculations.get(ref, {}).get("operands", []) for n in operand_sources(op["ref"], calculations)]


def calculate(action, sources, calculations, question):
    if not any(op.ref.startswith(("S", "C")) for op in (action.left, action.right)):
        raise ValueError("Укажите источник из документа хотя бы для одного операнда")
    (left, left_ref), (right, right_ref) = [_operand(op, sources, calculations, question) for op in (action.left, action.right)]
    operation, symbol = {"add": (operator.add, "+"), "subtract": (operator.sub, "−"),
                         "multiply": (operator.mul, "×"), "divide": (operator.truediv, "÷"),
                         "percent": (lambda a, b: a * 100 / b, "÷")}[action.operation]
    try:
        with localcontext() as ctx:
            ctx.prec = 32
            result = operation(left, right)
    except (DivisionByZero, InvalidOperation, ZeroDivisionError) as exc:
        raise ValueError("Расчёт не определён для этих операндов") from exc
    value = format(result, "f")
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    suffix = " × 100" if action.operation == "percent" else ""
    return {"value": value, "unit": action.unit,
            "expression": f"{left} {symbol} {right}{suffix} = {value} {action.unit}".strip(),
            "operands": [left_ref, right_ref]}
