"""Document agent entry point, persisted citations and execution trace."""
import re

from .document_agent import run
from .document_ingestion import list_documents
from .retrieval import Trace
from .session_manager import ChatMessage, get_session


def answer_question(session_id: str, question: str, k: int = 5) -> str:
    return answer_with_sources(session_id, question, k).content


def answer_with_sources(session_id: str, question: str, k: int = 5, *, document_ids=None, emit=None) -> ChatMessage:
    session = get_session(session_id)
    result, _ = prepare_answer(session_id, question, session.messages, k, document_ids=document_ids, emit=emit)
    session.messages.extend((ChatMessage("user", question), result))
    return result


def prepare_answer(session_id, question, history, k=5, *, document_ids=None, emit=None, resume=None):
    trace = Trace(emit or (lambda event: None))
    available = {doc.id: doc for doc in list_documents(session_id)}
    selection = list(available) if document_ids is None else list(document_ids)
    if resume is not None and not set(selection).issubset(available):
        raise ValueError("Один из исходных документов недоступен.")
    # D1, D2, ... refer to the order selected for this question, even after reopening the chat.
    docs = [available[doc_id] for doc_id in selection if doc_id in available]
    trace.start("question", "Вопрос получен")
    trace.finish("question", f"Документов для агента: {len(docs)}", queries=[question])
    if docs:
        if resume is None:
            answer, sources = run(session_id, question, docs, history, trace, k)
        else:
            answer, sources = run(session_id, question, docs, history, trace, k, resume=resume)
    else:
        answer, sources = "Добавьте документ или дождитесь окончания обработки.", []
    def link(match):
        n = int(match.group(1))
        return f"[{n}](#source-{n})" if 1 <= n <= len(sources) else ""
    answer = re.sub(r"\[(\d+)\](?:\(#source-\d+\))?", link, answer)
    trace.start("context", "Источники агента")
    trace.finish("context", f"Источников в подборке: {len(sources)}", hits=sources)
    trace.start("answer", "Ответ")
    confirmed = next((s for s in trace.steps.values() if s.get("action") == "finish" and s.get("verdict") == "ok"), {})
    trace.finish("answer", "Проверка пройдена" if confirmed else answer.split("\n", 1)[0],
                 outcome="verified" if confirmed else "partial")
    quotes = confirmed.get("checked_quotes", []) if confirmed else [
        quote for step in trace.steps.values() for quote in step.get("partial_quotes", [])]
    result = ChatMessage("assistant", answer, sources=sources, trace=list(trace.steps.values()),
                         citations=quotes, confidence=confirmed.get("confidence", "low"))
    return result, getattr(trace, "checkpoint", None)


