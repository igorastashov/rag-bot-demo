"""Private state needed to resume a bounded document investigation."""
from .agent_tools import Citation
from .calculation_evidence import result_quotes
from .citations import _literal
from .comparison_answer import TableSection


def save_tables(comparisons):
    return {"rows":comparisons.rows, "ready":comparisons.ready_marker,
            "sections":{key:{"text":section.text, "summary":section.summary,
                             "citations":[c.model_dump() for c in section.citations]}
                        for key,section in comparisons.sections.items()}}


def restore_tables(comparisons, state):
    comparisons.rows = {int(key):{int(n):v for n,v in rows.items()} for key,rows in state["rows"].items()}
    comparisons.ready_marker = state["ready"]
    comparisons.sections = {key:TableSection(section["text"], [Citation(**c) for c in section["citations"]], section["summary"])
                            for key,section in state["sections"].items()}


def pause_report(trace, reason, checkpoint, *, resumable=True):
    sources = checkpoint["sources"]
    computations = checkpoint["calculations"]
    analyses = checkpoint["analyses"]
    text = [reason]
    quotes = []
    completed = []
    all_results = [*computations.values(),*analyses]
    feedback = list(dict.fromkeys(r["review_feedback"] for r in all_results if r.get("review_feedback")))
    calculated = [(k,c["expression"]) for k,c in computations.items() if not c.get("review_feedback")][-2:]
    valid_series = [(n,a) for n,a in enumerate(analyses,1) if not a.get("review_feedback") and not a.get("plot_rejected")]
    if valid_series:
        number, analysis = valid_series[-1]
        labels = analysis.get("labels") or []
        readings = [f"{labels[i]} {value}" if i<len(labels) else str(value)
                    for i,value in enumerate(analysis["values"][:8])]
        calculated.append((f"P{number}", analysis["title"]+" · "+", ".join(readings)+" "+analysis["unit"]))
    # Other drafts may have reused the same disputed operand under another
    # result ID. Leave all tentative numbers in the tool trace until review.
    for ref, label in ([] if feedback else calculated):
        try:
            proof = result_quotes(ref, sources, computations, analyses)
        except ValueError:
            continue
        if proof:
            links = " ".join(f"[{n}]" for n in dict.fromkeys(q["source"] for q in proof))
            completed.append(f"{label} {links}")
            quotes.extend(proof)
    if completed:
        text.extend(["Промежуточный расчёт", *("- "+s for s in completed)])
    elif sources:
        # A retrieved page alone cannot attest to a claim. Show only a literal
        # that was actually selected and can be found again in the saved source.
        shown_docs = set()
        for obs in reversed(checkpoint["observations"]):
            entries = obs.get("result")
            if not isinstance(entries,list):
                continue
            for entry in entries:
                for item in entry.get("цитаты", []) if isinstance(entry,dict) else []:
                    n = int(item["ref"][1:])
                    if sources[n-1]["document_id"] in shown_docs or item.get("candidate"):
                        continue
                    field = "layout" if sources[n-1].get("kind")=="page" else "text"
                    body = sources[n-1].get(field) or ""
                    try:
                        match = _literal(item["цитата"], body)
                    except ValueError:
                        continue
                    if match and any(c.isalpha() for c in match.group()):
                        quotes.append({"source":n, "doc_id":sources[n-1]["document_id"], "page":sources[n-1]["page"],
                                       "field":field, "start":match.start(), "stop":match.end(), "quote":match.group()})
                        shown_docs.add(sources[n-1]["document_id"])
                        excerpt = " ".join(match.group().split())
                        completed.append(f"{sources[n-1].get('name','Источник')}: «{excerpt}» [{n}]")
                        break
                if len(completed)>=3:
                    break
            if len(completed)>=3:
                break
        if completed:
            text.extend(["Найдено в источниках", *("- "+s for s in completed)])
    latest = checkpoint["observations"][-1] if checkpoint["observations"] else {}
    if feedback:
        text.append("Проверка расчёта: "+feedback[-1])
    elif latest.get("tool") == "finish" and latest.get("error"):
        text.append("Проверка ответа не подтвердила черновик. Можно открыть найденные источники.")
    elif latest.get("error"):
        text.append("Последний шаг: "+latest["error"][:360])
    tasks = [s["task"] for s in checkpoint["remaining"]]
    if tasks:
        text.extend(["Осталось выполнить", *("- "+s for s in tasks)])
    if not tasks and not completed:
        text.append("Предстоит найти подтверждающие строки и проверить результат по оригиналу.")
    if resumable:
        trace.checkpoint = checkpoint
    trace.start("pause", "Пауза" if resumable else "Работа остановлена")
    trace.finish("pause", reason, partial_quotes=quotes, remaining=checkpoint["remaining"], resumable=resumable,
                 unresolved_calculation=bool(feedback))
    return "\n\n".join(text)
