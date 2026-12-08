"""Structured choices for the document agent and a citation-bound decimal calculator."""
from decimal import Decimal, DivisionByZero, InvalidOperation, localcontext
from functools import lru_cache
import operator
import re
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator, model_validator
from sgr_agent_core.next_step_tool import NextStepToolsBuilder

from .config import ANALYSIS_CODE_CHARS
from .page_evidence import Region
from .quantity_units import PREFIX, currency, layout_prefix, printed_prefix, prefix_exponent


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @field_validator("quote", mode="before", check_fields=False)
    @classmethod
    def compact_quote_spacing(cls, value):
        return " ".join(value.split()) if isinstance(value,str) else value


class SearchTarget(Schema):
    document: str = Field(pattern=r"^(D[1-9]\d*|all)$", description="Document alias from the catalogue, or all if unknown.")
    query: str = Field(min_length=1, max_length=400, description="One independent lookup: subject, measure and applicable periods.")


class SearchFormulations(Schema):
    queries: list[str] = Field(max_length=2, description="Alternative phrasings for the same lookup. Keep the exact objects, numbers and conditions.")
    terms: list[str] = Field(max_length=30, description="Words or exact phrases from the question or the search formulations.")


class Search(Schema):
    """Find document passages using semantic and lexical retrieval."""
    tool_name: ClassVar[str] = "search"
    query: str = Field(min_length=1, max_length=700)
    targets: list[SearchTarget] = Field(default_factory=list, max_length=8,
        description="Independent lookups or a document scope. Do not repeat a single unscoped query here.")
    formulations: SearchFormulations | None = Field(default=None,
        description="Generate for a single lookup, including a single scoped target. Omit for multiple independent targets.")


class ReadPage(Schema):
    """Read pixels and extract text from the specified original page or region."""
    tool_name: ClassVar[str] = "read_page"
    document: str = Field(description="Document alias D1, D2 etc.")
    page: int = Field(ge=1)
    region: Region
    focus: str = Field(min_length=1, max_length=700)


class Operand(Schema):
    ref: str = Field(description="S1 etc for a source, C1 etc for prior result, Q for a number in the user's question")
    quote: str = Field(default="", max_length=320, description="Exact excerpt for S, C or Q. For a registered input such as S2.1 leave empty.")
    value: str = Field(default="", max_length=60, description="Printed token including sign. For a registered input such as S2.1 leave empty.")
    scale: Literal["printed","base"] = Field(default="printed", description="printed keeps the printed scale. base applies the quoted thousand/million/billion/trillion multiplier once. Use for comparable inputs in base units.")


class MissingOperand(ValueError):
    """An operand needs a different or more complete source."""

    def __init__(self, operand, detail=None):
        self.operand = operand
        super().__init__(detail or f"Значение {operand.value} в {operand.ref} отсутствует либо неоднозначно. "
                         "Укажите в value напечатанное число, в quote дословно скопируйте подпись, число и единицу. "
                         "Для пересчёта тысяч или миллионов в единицы используйте scale=base.")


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
    """Run local numerical Python over cited inputs and optionally plot a series."""
    tool_name: ClassVar[str] = "python_analysis"
    points: list[DataPoint] = Field(min_length=1, max_length=32)
    code: str = Field(min_length=1, max_length=ANALYSIS_CODE_CHARS, description="Plain numeric Python using tuple values in points order. Up to 40 assignments including all branches. Return the answer in result. For a separate plotted series assign chart_values. Use values[0], sum, slices, mean, round and at most one for x in values loop. other_series[argmax(series)] or argmin selects the first zero-based extremum (1–32 values). If/elif/else or a ternary assignment may compare two numbers with ==, !=, <, <=, >, >=. Assign numeric values inside branches without loops. Measurement thresholds need verified inputs. Inputs with scale=base are already converted. No Markdown, imports, points, dicts or print.")
    result_labels: list[str] = Field(default_factory=list,max_length=32,
        description="Ordered labels of the answer in result.")
    chart: Literal["none", "bar", "line"]
    chart_labels: list[str] = Field(default_factory=list, max_length=32,
        description="Ordered labels of plotted points. chart_values = values uses the input labels by default. Label derived series explicitly.")
    chart_unit: str | None = Field(default=None, max_length=60,
        description="Unit of the plotted series. Required for a separate chart_values series, including an empty string for dimensionless quantities.")
    title: str = Field(min_length=1, max_length=120)
    unit: str = Field(max_length=60)

    @field_validator("result_labels", "chart_labels")
    @classmethod
    def label_lengths(cls, labels):
        if any(not label.strip() or len(label)>80 for label in labels):
            raise ValueError("Подпись результата должна содержать от 1 до 80 символов.")
        return labels


class PlannedTask(Schema):
    task: str = Field(min_length=1, max_length=180)
    tool: Literal["search", "read_page", "compare_columns", "calculate", "python_analysis", "finish"]

    @field_validator("task", mode="before")
    @classmethod
    def caption(cls, value):
        return value[:179] + "…" if isinstance(value,str) and len(value)>180 else value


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

    @field_validator("finding", "goal", "requested_format", mode="before")
    @classmethod
    def shorten_caption(cls, value, info):
        # The caption is presentation text. Never truncate evidence or tool arguments.
        limit = {"finding":280, "goal":260, "requested_format":180}[info.field_name]
        if isinstance(value, str) and len(value) > limit:
            return value[:limit-1].rstrip() + "…"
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
    correction: str | None = Field(min_length=1, max_length=360,
        description="Null when the draft passes all checks. Otherwise state one concrete discrepancy and the required correction first. Never write a success message here.")

    @field_validator("correction", mode="before")
    @classmethod
    def short_correction(cls, value):
        if isinstance(value, str):
            value = value.strip()
            return value[:359].rstrip()+"…" if len(value)>360 else value
        return value


class ChartVerdict(Verdict):
    chart_matches_question: bool = Field(description="Check the actual plotted values, units, labels, order and scope against the user's requested figure independently of the written answer.")
    source_to_recheck: int | None = Field(ge=1, description="If a numerical input represents the wrong measure, period or object, give its original source number from operands.sources. Null for correct inputs, including a formula, axis, label or presentation mistake with the right inputs.")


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
    answer: str = Field(min_length=1, max_length=9500, description="Direct answer in the requested format. Cite measured facts with [N]. After each calculated result use its executed [C1] or [P1] ID; it links all original operands automatically. Include work only when asked.")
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
    return " ".join(s.translate(_MINUS).split()).casefold()


# Spaces can group integer digits. A space following a fractional part
# separates two cells, even when the next cell begins with three digits.
_DIGITS = r"(?:\d{1,3}(?:[ \u00a0\u202f]\d{3}(?!\d))+|\d+)(?:[.,'’]\d+)*"
_MINUS = str.maketrans("−–","--")
_NUMBERS = re.compile(rf"(?<!\d)(?:\([+−–-]?{_DIGITS}\)|[+−–-]?{_DIGITS})")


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
    header_proof = None
    registered = re.fullmatch(r"S([1-9]\d*)\.([1-9]\d*)", op.ref)
    if registered:
        n, i = map(int, registered.groups())
        values = sources[n-1].get("verified_inputs",[]) if n<=len(sources) else []
        if i>len(values):
            if not (n<=len(sources) and op.quote and op.value):
                raise MissingOperand(op, f"{op.ref} отсутствует в реестре подтверждённых чисел. Выберите input_ref из результатов поиска.")
            # A generated slot may be absent although the same source contains
            # the supplied original quote. It must pass the full raw-input check.
            op = op.model_copy(update={"ref":f"S{n}"})
        else:
            item = values[i-1]
            if ((op.value and numeric(op.value)!=numeric(item["value"])) or (op.quote and
                    not re.search(r"(?<!\w)"+re.escape(compact(op.quote))+r"(?!\w)",compact(item["quote"])))):
                raise MissingOperand(op, f"{op.ref} относится к «{item['quote']}», число {item['value']}. "
                                     "Выберите input_ref нужного показателя и передайте его без повторной value и quote.")
            header_proof = item.get("context_quote")
            op = op.model_copy(update={"ref":f"S{n}", "value":item["value"], "quote":item["quote"]})
    src = {}
    if op.ref == "Q":
        fields = {"question": question}
    elif op.ref in calculations:
        previous = calculations[op.ref]
        fields = {"calculation": (previous["value"]+" "+previous.get("unit","")).strip()}
    elif re.fullmatch(r"S[1-9]\d*", op.ref) and int(op.ref[1:]) <= len(sources):
        src = sources[int(op.ref[1:]) - 1]
        fields = {k:src[k] for k in ("table","layout") if src.get(k)} if src.get("kind")=="page" else {"text":src["text"]}
    else:
        raise MissingOperand(op, "Неизвестная ссылка на операнд")
    # All comparisons below are on full original tokens inside the quoted
    # passage. Even a unique number elsewhere cannot repair a fabricated quote.
    pattern = r"\s+".join(map(re.escape,op.quote.translate(_MINUS).strip().split()))
    if not pattern:
        raise MissingOperand(op)
    for field,body in fields.items():
        excerpts = list(re.finditer(pattern,body.translate(_MINUS),re.I))
        if field=="calculation":
            # C references identify the immutable result directly.
            excerpts = [re.match(r".+",body)]
        if len(excerpts)!=1:
            continue
        tokens = list(_NUMBERS.finditer(body))
        grouping = _source_grouping([m[0].strip("()+−-") for m in tokens])
        target = numeric(op.value,grouping=grouping)
        matches = []
        for excerpt in excerpts:
            for token in tokens:
                if token.start()<excerpt.start() or token.end()>excerpt.end():
                    continue
                # Numeric input never drops a separately printed sign, or
                # treats the numeric suffix of a product code as a measurement.
                if re.search(r"(?:[±−+–-][^\S\n]*|[\w/])$", body[:token.start()]):
                    continue
                try:
                    value = numeric(token[0],grouping=grouping)
                except ValueError:
                    continue
                prefix = printed_prefix(body,token,excerpt.span(),src.get("table_row"))
                table_unit = None
                if not prefix and field=="layout":
                    table_unit = layout_prefix(body,token)
                    if table_unit:
                        prefix = table_unit[0]
                power = int(prefix.lastgroup[1:]) if prefix else 0
                # A power-of-ten shift preserves every digit, even beyond the
                # default Decimal context precision.
                digits = value.as_tuple()
                base = Decimal((digits.sign,digits.digits,digits.exponent+power))
                if target!=value and (not prefix or target!=base):
                    continue
                convert = op.scale=="base" or target!=value
                if convert and not prefix:
                    continue
                result = base if convert else value
                start,stop = excerpt.span()
                proof = {"ref":op.ref,"value":token[0],"input_value":format(result,"f"),"field":field}
                if header_proof:
                    proof["context_quote"] = header_proof
                suffix = body[(prefix or token).end():].split("\n",1)[0]
                code = currency(suffix)
                if code:
                    proof["currency"] = code
                if src.get("document_id"):
                    proof["doc_id"] = src["document_id"]
                if prefix:
                    scale_start,scale_stop = prefix.span()
                    if table_unit:
                        _, (scale_start,scale_stop),(h_start,h_stop),row_start = table_unit
                        proof["column_quote"] = {"quote":body[h_start:h_stop],"field":field,"start":h_start,"stop":h_stop}
                        if token.end()-row_start<=250:
                            start = min(start,row_start)
                    else:
                        start,stop = min(start,scale_start),max(stop,scale_stop)
                    proof.update(multiplier=str(10**power), scale="base" if convert else "printed",
                                 scale_quote={"quote":body[scale_start:scale_stop],"field":field,"start":scale_start,"stop":scale_stop})
                proof.update(quote=body[start:stop],start=start,stop=stop)
                matches.append((result,proof))
        if len(matches)==1:
            return matches[0]
        if matches:
            break
    raise MissingOperand(op)


def operand_sources(ref, calculations):
    if ref.startswith("S"):
        return [int(ref[1:])]
    return [n for op in calculations.get(ref, {}).get("operands", []) for n in operand_sources(op["ref"], calculations)]


def _common_scale(value, proof, power):
    """Express a verified operand in the requested decimal scale for an operation."""
    incoming = 0 if proof.get("scale")=="base" else len(proof.get("multiplier","1"))-1
    digits = value.as_tuple()
    result = Decimal((digits.sign,digits.digits,digits.exponent+incoming-power))
    proof["input_value"] = format(result,"f")
    return result


def calculate(action, sources, calculations, question):
    if not any(op.ref.startswith(("S", "C")) for op in (action.left, action.right)):
        raise ValueError("Укажите источник из документа хотя бы для одного операнда")
    (left, left_ref), (right, right_ref) = [_operand(op, sources, calculations, question) for op in (action.left, action.right)]
    if action.operation in ("add","subtract","percent"):
        codes = {r["currency"] for r in (left_ref,right_ref) if r.get("currency")}
        unit = action.unit.strip()
        magnitude = PREFIX.match(unit)
        declared = currency(unit[magnitude.end():] if magnitude else unit)
        if action.operation!="percent" and declared:
            codes.add(declared)
        if len(codes)>1:
            raise ValueError("Валюта суммы или сравниваемых величин различается. Укажите подтверждённый курс и сначала пересчитайте сумму.")
    if action.operation in ("add","subtract","percent") and any(ref.get("multiplier") for ref in (left_ref,right_ref)):
        if not all(ref.get("multiplier") for ref in (left_ref,right_ref)):
            # A bare value may belong to a page-wide scaled column. Its scale
            # cannot be deduced from the other operand.
            if any(ref.get("scale")!="base" for ref in (left_ref,right_ref) if ref.get("multiplier")):
                raise ValueError("Разные входные масштабы: укажите scale=base для величины с приставкой и процитируйте единицу второго числа.")
        power = 0 if action.operation=="percent" else prefix_exponent(action.unit)
        left,right = _common_scale(left,left_ref,power),_common_scale(right,right_ref,power)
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
