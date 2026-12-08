from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue
import json
import re
import logging
import os
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import jobs, workspace, passages
from .config import get_settings
from .document_ingestion import MAX_UPLOAD_BYTES, list_documents
from .document_text import DocumentError
from .page_evidence import Region, render
from .page_marks import locate
from .office_preview import legacy_pages
from .rag_pipeline import prepare_answer
from .session_manager import ChatMessage


@asynccontextmanager
async def lifespan(app):
    if not get_settings().is_session_scope:
        raise RuntimeError("Для веб-приложения требуется RAG_SCOPE=session.")
    db = workspace.initialize()
    try:
        jobs.restore()
        yield
    finally:
        db.close()


app = FastAPI(title="Чат по документам", lifespan=lifespan)
logger = logging.getLogger(__name__)
COOKIE = "rag_workspace"
answer_workers = ThreadPoolExecutor(max_workers=6, thread_name_prefix="answers")
public_origin = urlsplit(os.getenv("DROP_RAG_PUBLIC_ORIGIN", "").rstrip("/"))
if public_origin.geturl() and (
    public_origin.scheme != "https" or not public_origin.hostname
    or public_origin.username is not None or public_origin.path
    or public_origin.query or public_origin.fragment
):
    raise ValueError("DROP_RAG_PUBLIC_ORIGIN must be an HTTPS origin, without a path or credentials.")


def browser_origin(request: Request) -> str:
    host = request.url.netloc.lower()
    if host == public_origin.netloc.lower() and public_origin.hostname:
        return f"https://{host}"
    return f"{request.url.scheme}://{host}"


@app.middleware("http")
async def private_api(request: Request, call_next):
    if not request.url.path.startswith("/api/"):
        return await call_next(request)
    origin = request.headers.get("origin")
    if request.method == "POST" and origin and origin != browser_origin(request):
        response = JSONResponse({"detail": "Недоступно."}, 403)
    else:
        response = await call_next(request)
    response.headers["Cache-Control"] = "private, no-store"
    return response


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=32_000)
    document_id: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
    continuation_id: str | None = Field(default=None, pattern="^[A-Za-z0-9_-]{32}$")
    request_id: UUID | None = None


def confirms_continuation(text):
    return re.fullmatch(r"(?:ок|ok|продолжай(?:те)?|продолжить|продолжи|да[, ]+продолжай(?:те)?)\s*[.!]*",
                        text.strip(), re.IGNORECASE) is not None


def owned_session(session_id: UUID, request: Request) -> str:
    sid = str(session_id)
    if not workspace.owns(request.cookies.get(COOKIE), sid):
        raise HTTPException(404, "Чат не найден.")
    return sid


def choose_session(request, response, new):
    current = request.cookies.get(COOKIE)
    sid, token = workspace.open_session(current, new)
    secure = browser_origin(request).startswith("https://")
    if secure and token is None:
        token = current
    if token:
        response.set_cookie(COOKIE, token, max_age=365 * 86400, httponly=True,
                            samesite="lax", secure=secure)
    return {"id": sid}


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/workspace")
def open_workspace(request: Request, response: Response):
    return choose_session(request, response, False)


@app.post("/api/sessions", status_code=201)
def new_session(request: Request, response: Response):
    return choose_session(request, response, True)


@app.get("/api/sessions/{session_id}")
def session_details(sid: str = Depends(owned_session)):
    messages = workspace.messages(sid)
    # Earlier BM25 traces stored the formulation but used the same tokenizer.
    for message in messages:
        for step in message.get("trace") or []:
            if step.get("metric") == "bm25":
                for group in step.get("groups", []):
                    if "terms" not in group and isinstance(group.get("query"), str):
                        group["terms"] = passages.bm25_terms(group["query"])
    return {"id": sid, "messages": messages, **jobs.activity(sid)}


@app.get("/api/sessions/{session_id}/activity")
def session_activity(sid: str = Depends(owned_session)):
    return jobs.activity(sid)


def job_response(sid, jid, background):
    if background:
        return JSONResponse({"job_id": jid}, 202)
    return jobs.result(sid, jid, wait=True)


@app.exception_handler(DocumentError)
async def document_error(request, exc):
    return JSONResponse({"detail": str(exc)}, 422)


@app.post("/api/sessions/{session_id}/documents", status_code=201)
def upload_document(sid: str = Depends(owned_session), file: UploadFile | None = File(default=None),
                    text: str | None = Form(default=None), background: bool = False):
    if (file is None) == (text is None):
        raise HTTPException(422, "Добавьте один файл или вставьте текст.")
    if file is not None and file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Файл превышает 200 МБ.")
    jid = jobs.upload(sid, (file.filename or "Документ") if file else "Вставленный текст",
                      file.file if file else BytesIO(text.strip().encode()))
    return job_response(sid, jid, background)


class TableMarkRequest(BaseModel):
    chunk_index: int = Field(ge=0)
    anchors: list[str] = Field(default_factory=list, max_length=60)


class MarkRequest(BaseModel):
    exact_only: bool = False
    graph_span: tuple[int,int] | None = None
    quote_spans: list[tuple[int,int]] = Field(default_factory=list, max_length=60)
    anchors: list[str] = Field(default_factory=list, max_length=60)
    table_rows: list[TableMarkRequest] = Field(default_factory=list, max_length=30)
    fallback: str = Field(default="", max_length=14000)
    region: Region = "full"


class IndexMarksRequest(BaseModel):
    search: bool = False
    chunk_index: int | None = Field(default=None, ge=0)
    channels: list[str] = Field(default_factory=list, max_length=2)
    matches: list[tuple[int,int]] = Field(default_factory=list, max_length=4000)
    spans: list[tuple[int,int]] = Field(default_factory=list, max_length=1000)


@app.post("/api/sessions/{session_id}/documents/{document_id}/pages/{page}/index-marks")
def document_index_marks(document_id: str, page: int, body: IndexMarksRequest, sid: str = Depends(owned_session)):
    if not re.fullmatch(r"[a-f0-9]{64}", document_id) or page < 1:
        raise HTTPException(404, "Документ не найден.")
    from .index_marks import page_index
    from .structured_tables import index_marks
    try:
        if not (passages.folder(sid)/document_id/"document.json").is_file():
            raise FileNotFoundError(document_id)
        tables = index_marks(sid, document_id, page, body.chunk_index, body.channels, body.matches, body.search)
        if body.search and tables["chunks"]:
            return tables
        native = page_index(sid, document_id, page, body.chunk_index, body.channels, body.matches, body.spans, body.search)
        for key in ("chunks","marks","mapped","total"):
            native[key] += tables[key]
        return native
    except (FileNotFoundError, ValueError, IndexError):
        raise HTTPException(404, "Страница не найдена.")


@app.post("/api/sessions/{session_id}/documents/{document_id}/office-preview")
def old_office_preview(document_id: str, body: MarkRequest, sid: str = Depends(owned_session)):
    if not re.fullmatch(r"[a-f0-9]{64}", document_id):
        raise HTTPException(404, "Документ не найден.")
    try:
        return legacy_pages(sid, document_id, body.fallback)
    except (FileNotFoundError, ValueError):
        raise HTTPException(422, "Не удалось открыть постраничный просмотр.")


@app.post("/api/sessions/{session_id}/documents/{document_id}/pages/{page}/marks")
def page_marks(document_id: str, page: int, body: MarkRequest, sid: str = Depends(owned_session)):
    if not re.fullmatch(r"[a-f0-9]{64}", document_id):
        raise HTTPException(404, "Документ не найден.")
    try:
        anchors = [s for s in body.anchors if len(s)<=4000] if body.exact_only else [s[:400] for s in body.anchors]
        graph_excerpt = False
        if body.exact_only and body.graph_span and len(anchors)==1:
            a,b = body.graph_span
            data = passages.read_document(sid, document_id)
            pages = {r["page"] for r in data["chunks"] if 0 <= r["start"] < b and r["stop"] > a}
            graph_excerpt = pages == {page} and 0 <= a < b <= len(data["text"]) and data["text"][a:b] == anchors[0]
        spans = [body.graph_span, *body.quote_spans] if graph_excerpt else body.quote_spans
        result = locate(sid, document_id, page, anchors, body.fallback, body.region, body.exact_only, graph_excerpt, spans)
        if body.table_rows:
            from .structured_tables import row_marks
            refs = [(r.chunk_index, [a for a in r.anchors if 0 < len(a) <= 4000])
                    for r in body.table_rows]
            annotation = row_marks(sid, document_id, page, [(seq,a) for seq,a in refs if a])
            if annotation:
                result["marks"].extend(annotation)
                result["mode"] = "table_cells"
        return result
    except (FileNotFoundError, ValueError, IndexError):
        raise HTTPException(404, "Страница не найдена.")


@app.get("/api/sessions/{session_id}/documents/{document_id}/pages/{page}/image")
def page_image(document_id: str, page: int, region: Region = "full", sid: str = Depends(owned_session)):
    if not re.fullmatch(r"[a-f0-9]{64}", document_id):
        raise HTTPException(404, "Документ не найден.")
    try:
        image = render(sid, document_id, page, region)
    except (FileNotFoundError, ValueError, IndexError):
        raise HTTPException(404, "Страница не найдена.")
    return Response(image, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})


@app.get("/api/sessions/{session_id}/documents/{document_id}/text")
def document_text(document_id: str, sid: str = Depends(owned_session)):
    if not re.fullmatch(r"[a-f0-9]{64}", document_id):
        raise HTTPException(404, "Документ не найден.")
    try:
        document = passages.read_document(sid, document_id)
        with passages.index(sid) as db:
            document["table_chunks"] = [dict(r) for r in db.execute(
                "SELECT t.seq,t.page,p.body AS text FROM docling_rows t JOIN passages p ON p.rowid=t.passage "
                "WHERE t.doc=? ORDER BY t.seq", (document_id,))]
        return document
    except FileNotFoundError:
        raise HTTPException(404, "Документ не найден.")


@app.get("/api/sessions/{session_id}/messages/{request_id}")
def answer_status(request_id: UUID, sid: str = Depends(owned_session)):
    state = workspace.answer_request(sid, str(request_id))
    if state is None:
        raise HTTPException(404, "Запрос не найден.")
    return state


@app.post("/api/sessions/{session_id}/messages", status_code=201)
def send_message(body: Question, sid: str = Depends(owned_session), stream: bool = False):
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Напишите вопрос.")
    request_id = str(body.request_id) if stream and body.request_id else None
    stream_headers = {"X-Accel-Buffering": "no"}

    def reconnect():
        state = workspace.answer_request(sid, request_id)
        state["accepted"] = True
        return StreamingResponse(iter([json.dumps(state, ensure_ascii=False) + "\n"]),
                                 media_type="application/x-ndjson", headers=stream_headers)

    if request_id and workspace.answer_request(sid, request_id):
        return reconnect()
    if body.continuation_id and not confirms_continuation(question):
        raise HTTPException(422, "Подтвердите продолжение работы.")
    token = body.continuation_id
    if "continuation_id" not in body.model_fields_set and confirms_continuation(question):
        token = workspace.continuation_id(sid)
    if token and workspace.continuation_id(sid) != token:
        raise HTTPException(409, "Это продолжение уже недоступно. Проверьте последнее сообщение.")
    ready_ids = [doc.id for doc in list_documents(sid)]
    if not token and body.document_id is not None:
        if body.document_id not in ready_ids:
            raise HTTPException(404, "Документ ещё не готов или недоступен.")
        ready_ids = [body.document_id]

    def answer(emit=None):
        with workspace.answer_guard(sid, wait=not token):
            task = workspace.continuation(sid, token) if token else {}
            doc_ids = task.get("document_ids", ready_ids)
            if token and not set(doc_ids).issubset(doc.id for doc in list_documents(sid)):
                raise workspace.TurnConflict("Один из исходных документов недоступен. Продолжение сохранено.")
            history = workspace.messages(sid, before=task.get("original_turn"))
            # Continuation handles are UI capabilities, never part of model history.
            for item in history:
                item.pop("continuation_id", None)
            message, snapshot = prepare_answer(
                sid, task.get("question", question), [ChatMessage(**item) for item in history],
                document_ids=doc_ids, emit=emit, resume=task.get("snapshot"))
            return workspace.save_turn(sid, question, asdict(message), snapshot=snapshot,
                                       document_ids=doc_ids, resumed_from=token, request_id=request_id)

    if stream:
        if request_id and not workspace.start_answer_request(sid, request_id):
            return reconnect()
        events = Queue()

        def report_error(message, *, refresh=False):
            if request_id:
                workspace.fail_answer_request(sid, request_id, message)
            events.put({"error": message, "refresh": refresh})

        def generate():
            try:
                result = answer(lambda step: events.put({"step": step}))
                events.put({"answer": result})
            except workspace.TurnConflict as exc:
                report_error(str(exc), refresh=True)
            except Exception:
                logger.exception("Streaming question failed")
                report_error("Не удалось завершить запрос. Попробуйте ещё раз.")
            finally:
                events.put(None)

        def lines():
            yield '{"accepted":true}\n'
            while True:
                try:
                    event = events.get(timeout=8)
                except Empty:
                    yield '{"heartbeat":true}\n'
                    continue
                if event is None:
                    break
                yield json.dumps(event, ensure_ascii=False) + "\n"

        answer_workers.submit(generate)
        return StreamingResponse(lines(), media_type="application/x-ndjson", headers=stream_headers)
    try:
        return answer()
    except workspace.TurnConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except Exception as exc:
        logger.exception("Question failed for session %s", sid)
        raise HTTPException(502, "Не удалось получить ответ от модели. Попробуйте ещё раз.") from exc


@app.post("/api/sessions/{session_id}/graph")
def create_graph(sid: str = Depends(owned_session), background: bool = False):
    return job_response(sid, jobs.graph(sid), background)


@app.get("/api/sessions/{session_id}/jobs/{job_id}/result")
def job_result(job_id: UUID, sid: str = Depends(owned_session)):
    try:
        result = jobs.result(sid, str(job_id))
    except KeyError:
        raise HTTPException(404, "Задание не найдено.")
    if result is None:
        raise HTTPException(409, "Обработка продолжается.")
    return result


@app.get("/api/sessions/{session_id}/jobs/{job_id}/graph-preview")
def graph_preview(job_id: UUID, sid: str = Depends(owned_session)):
    try:
        return {"facts": jobs.graph_preview(sid, str(job_id))}
    except KeyError:
        raise HTTPException(404, "Задание не найдено.")


@app.post("/api/sessions/{session_id}/jobs/{job_id}/retry", status_code=202)
def retry_job(job_id: UUID, sid: str = Depends(owned_session)):
    if not jobs.retry(sid, str(job_id)):
        raise HTTPException(409, "Повтор недоступен.")
    return {"job_id": str(job_id)}


frontend = Path(__file__).resolve().parents[1] / "ui" / "dist"
if frontend.is_dir():
    app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
