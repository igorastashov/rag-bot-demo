from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .config import get_settings
from .session_manager import get_session
from .pdf_ingestion import _extract_text_from_pdf_bytes  # type: ignore
from .graph_store import _build_pyvis_html, _session_history_to_text  # type: ignore
from .graph_workers import inference
from .embedder import encode_texts
from .llm_client import chat as app_llm_chat


logger = logging.getLogger(__name__)
_settings = get_settings()

# Глобальная блокировка, чтобы не запускать два построения графа параллельно
_build_lock = threading.Lock()

# Хранилище для результатов фоновых задач построения графа
_graph_build_tasks: Dict[str, Dict[str, Any]] = {}

# ─────────────────────────────────────────────────────────────────────────────
# Глобальный event loop для LightRAG (решает проблему "Lock bound to different loop")
# ─────────────────────────────────────────────────────────────────────────────

_lightrag_loop: Optional[asyncio.AbstractEventLoop] = None
_lightrag_loop_lock = threading.Lock()


def _get_or_create_lightrag_loop() -> asyncio.AbstractEventLoop:
    """
    Возвращает глобальный event loop для LightRAG.
    Loop создаётся один раз и работает в отдельном фоновом потоке.

    Это гарантирует, что все asyncio.Lock внутри LightRAG будут привязаны
    к одному и тому же event loop, даже при повторных вызовах построения графа.
    """
    global _lightrag_loop

    with _lightrag_loop_lock:
        if _lightrag_loop is not None and _lightrag_loop.is_running():
            return _lightrag_loop

        # Создаём новый loop
        _lightrag_loop = asyncio.new_event_loop()

        def _run_loop_forever():
            asyncio.set_event_loop(_lightrag_loop)
            _lightrag_loop.run_forever()

        loop_thread = threading.Thread(
            target=_run_loop_forever,
            name="lightrag-event-loop",
            daemon=True,
        )
        loop_thread.start()

        # Даём loop немного времени на старт
        import time
        time.sleep(0.1)

        logger.info("Created global LightRAG event loop in thread %s", loop_thread.name)
        return _lightrag_loop


def _run_in_lightrag_loop(coro) -> Any:
    """
    Запускает корутину в глобальном LightRAG event loop и блокирующе ждёт результата.

    Это позволяет переиспользовать один и тот же event loop для всех вызовов LightRAG,
    избегая ошибки "asyncio.Lock is bound to a different event loop".
    """
    loop = _get_or_create_lightrag_loop()
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    return future.result()  # Блокирующее ожидание результата

# Подключаем локальную копию LightRAG из sample_prj/LightRAG
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
LIGHTRAG_ROOT = PROJECT_ROOT / "sample_prj" / "LightRAG"

if LIGHTRAG_ROOT.is_dir() and str(LIGHTRAG_ROOT) not in sys.path:
    sys.path.insert(0, str(LIGHTRAG_ROOT))

try:
    from lightrag import LightRAG  # type: ignore
    from lightrag.utils import EmbeddingFunc, setup_logger as setup_lightrag_logger  # type: ignore
except ImportError as e:  # pragma: no cover - защитный код
    LightRAG = None  # type: ignore
    EmbeddingFunc = None  # type: ignore
    setup_lightrag_logger = None  # type: ignore
    logger.warning("LightRAG is not available: %s", e)


def _detect_embedding_dim() -> int:
    """
    Определить размерность эмбеддинга, используя текущий bge-m3 через app.embedder.
    """
    probe = encode_texts(["__lightrag_dim_probe__"])
    if not probe or not probe[0]:
        raise RuntimeError("Failed to detect embedding dimension from encode_texts().")
    return len(probe[0])


async def _embedding_func(texts: List[str]):
    """
    Async-обёртка над app.embedder.encode_texts для LightRAG.
    Возвращает numpy‑массив нужной формы.
    """
    import numpy as np

    if not texts:
        return np.empty((0, 0), dtype="float32")

    vectors = await asyncio.to_thread(encode_texts, texts)
    return np.asarray(vectors, dtype="float32")


async def _llm_model_func(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: Optional[List[dict]] = None,
    keyword_extraction: bool = False,
    **kwargs,
) -> str:
    """
    Async-обёртка над app.llm_client.chat для LightRAG (OpenAI‑совместимый интерфейс).
    """
    messages: List[dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if history_messages:
        messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})

    disable_thinking = os.getenv("GRAPH_DISABLE_THINKING", "").lower() in {"1", "true"}
    return await asyncio.wrap_future(inference.submit(
        app_llm_chat, messages, enable_thinking=False if disable_thinking else None,
    ))


async def _build_lightrag_graph_for_session_async(
    session_id: str,
    documents: Iterable[tuple[str, str, str]] = (),
    history=None, progress=None, export=None,
):
    """
    Асинхронное построение графа знаний через LightRAG для указанной сессии.

    Возвращает (summary_text, graph_html), где graph_html — уже готовый HTML для встраивания в UI.
    """
    if LightRAG is None or EmbeddingFunc is None or setup_lightrag_logger is None:
        return (
            "LightRAG недоступен (пакет lightrag не найден). "
            "Проверьте, что папка sample_prj/LightRAG присутствует и импортируется.",
            None,
        )

    session_state = get_session(session_id)
    pdf_paths = [Path(p) for p in session_state.attached_pdfs if Path(p).is_file()]
    history_text = _session_history_to_text(session_id).strip() if history is None else history

    if not pdf_paths and not history_text and not documents:
        return (
            "Добавьте документ или сообщение, чтобы построить граф.",
            None,
        )

    # Настраиваем логгер LightRAG
    setup_lightrag_logger("lightrag", level="INFO")

    # Рабочая директория LightRAG из конфига
    working_dir = _settings.lightrag_working_dir

    logger.info("Using LightRAG working_dir=%s", working_dir)

    # Workspace привязываем к session_id, чтобы логически изолировать данные
    workspace = f"session_{session_id}" + ("_docs" if history == "" else "")
    logger.info("Using LightRAG workspace=%s", workspace)

    embedding_dim = _detect_embedding_dim()
    logger.info("Detected embedding_dim=%d for LightRAG", embedding_dim)

    rag = LightRAG(
        working_dir=str(working_dir),
        workspace=workspace,
        graph_storage="Neo4JStorage",
        llm_model_func=_llm_model_func,
        llm_model_name=_settings.llm_model_name,
        embedding_func_max_async=1,
        embedding_batch_num=2,
        default_embedding_timeout=180,
        embedding_func=EmbeddingFunc(
            embedding_dim=embedding_dim,
            func=_embedding_func,
        ),
    )

    await rag.initialize_storages()

    async def insert_document(doc_id, name, text):
        await rag.ainsert([text], ids=[doc_id], file_paths=[name])
        state = await rag.doc_status.get_by_id(doc_id)
        if not state or state.get("status") != "processed":
            raise RuntimeError("Не удалось извлечь связи из документа.")

    try:
        documents = list(documents)
        for index, (document_id, name, full_text) in enumerate(documents):
            if progress:
                progress("entities", index, len(documents))
            task = asyncio.create_task(insert_document(document_id, name, full_text))
            try:
                while progress and not task.done():
                    done, _ = await asyncio.wait({task}, timeout=4)
                    if done:
                        break
                    try:
                        graph_part = await rag.chunk_entity_relation_graph.get_knowledge_graph("*", max_nodes=18)
                        labels = {n.id: n.labels[0] for n in graph_part.nodes if n.labels}
                        if labels:
                            links = [[labels[e.source], labels[e.target]] for e in graph_part.edges
                                     if e.source in labels and e.target in labels]
                            detail = json.dumps({"nodes": list(labels.values()), "edges": links[:24]}, ensure_ascii=False)
                            progress("entities", index, len(documents), detail)
                    except Exception:
                        logger.debug("Live graph preview unavailable", exc_info=True)
                await task
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

        # 1) Вставляем все PDF в LightRAG (полный текст, без повторного чанкинга Chroma)
        for pdf_path in pdf_paths:
            logger.info("Reading PDF for LightRAG: %s", pdf_path)
            raw_bytes = pdf_path.read_bytes()
            full_text, page_count = _extract_text_from_pdf_bytes(raw_bytes)

            if not full_text.strip():
                logger.warning(
                    "No text extracted from PDF '%s'. Skipping for LightRAG.",
                    pdf_path,
                )
                continue

            logger.info(
                "Inserting PDF into LightRAG: '%s' (pages=%d, chars=%d)",
                pdf_path.name,
                page_count,
                len(full_text),
            )

            await insert_document(pdf_path.name, str(pdf_path), full_text)

        # 2) Добавляем историю диалога как отдельный документ (если есть сообщения)
        if history_text:
            chat_doc_id = f"chat_{session_id}"
            logger.info(
                "Refreshing chat history in LightRAG for session %s (chars=%d)",
                session_id,
                len(history_text),
            )
            # Сначала аккуратно удаляем предыдущую версию чат-документа (если была),
            # чтобы новые факты из диалога (например, новые сущности и связи)
            # пересчитались и попали в граф.
            try:
                await rag.adelete_by_doc_id(chat_doc_id, delete_llm_cache=False)
            except Exception as e:  # защитный fallback, не роняем весь пайплайн
                logger.warning(
                    "Failed to delete previous chat document %s from LightRAG: %s",
                    chat_doc_id,
                    e,
                )

            await insert_document(chat_doc_id, f"chat://{session_id}", history_text)

        # 3) Собираем узлы и рёбра из графа LightRAG (оптимизированно)
        if progress:
            progress("layout", 0, 0)
        graph = rag.chunk_entity_relation_graph

        # Получаем все рёбра одним запросом к Neo4j (вместо O(N²) итераций)
        all_edges_data = await graph.get_all_edges()
        logger.info("LightRAG graph total edges: %d", len(all_edges_data))

        # Собираем уникальные узлы из рёбер + все метки
        all_entities = await graph.get_all_labels()
        logger.info("LightRAG graph total entities: %d", len(all_entities))

        # Neo4j's undirected scan can return the same relation in both orientations.
        from lightrag.utils import make_relation_chunk_key
        edges = {}
        for item in all_edges_data:
            a, b = item.get("source"), item.get("target")
            if not a or not b:
                continue
            key = make_relation_chunk_key(*sorted((a,b)))
            if key not in edges:
                edges[key] = {"source":a, "target":b, "type":item.get("description") or item.get("keywords",""),
                              "keywords":item.get("keywords",""),
                              "chunks":[k for k in (item.get("source_id") or "").split("<SEP>") if k]}
        nodes = [{"id":name, "label":name} for name in sorted(set(all_entities))]
        if not nodes:
            return "В документах не найдены сущности.", None
        summary = f"Сущностей: {len(nodes)} · Связей: {len(edges)}"
        if not export:
            return summary, _build_pyvis_html(nodes, list(edges.values()))
        # relation_chunks retains provenance beyond the graph storage's short source_id field.
        if edges and getattr(rag, "relation_chunks", None) is not None:
            stored = await rag.relation_chunks.get_by_ids(list(edges))
            for edge, record in zip(edges.values(), stored):
                if record and record.get("chunk_ids"):
                    edge["chunks"] = record["chunk_ids"]
        ids = list(dict.fromkeys(k for edge in edges.values() for k in edge["chunks"]))
        records = await rag.text_chunks.get_by_ids(ids) if ids else []
        chunks = {key:record for key,record in zip(ids,records) if record}
        data = await asyncio.to_thread(export, nodes, list(edges.values()), chunks)
        return summary, data

    finally:
        await rag.finalize_storages()


def build_lightrag_graph_for_session(
    session_id: str,
    documents: Iterable[tuple[str, str, str]] = (),
    *, history=None, progress=None, export=None,
):
    """
    Синхронный фасад для построения графа знаний.

    Запускает асинхронную логику в отдельном потоке, чтобы избежать
    конфликтов с уже работающим event loop.

    Использует глобальную блокировку _build_lock, чтобы предотвратить
    параллельные запуски построения графа (например, при повторном клике).
    """
    # Пытаемся захватить блокировку без ожидания
    if not _build_lock.acquire(blocking=False):
        logger.warning(
            "Graph build already in progress for another request, skipping."
        )
        return (
            "⏳ Граф уже строится. Пожалуйста, дождитесь завершения предыдущего запроса.",
            None,
        )

    try:
        # Используем глобальный event loop для LightRAG
        # (избегаем ошибки "Lock bound to different event loop")
        result = _run_in_lightrag_loop(
            _build_lightrag_graph_for_session_async(session_id, documents, history, progress, export)
        )
        return result
    except Exception as e:
        logger.exception("Graph build failed for session %s: %s", session_id, e)
        return (f"❌ Ошибка при построении графа: {e}", None)
    finally:
        _build_lock.release()


# ─────────────────────────────────────────────────────────────────────────────
# Неблокирующий API для фонового построения графа
# ─────────────────────────────────────────────────────────────────────────────


def start_graph_build_async(session_id: str) -> bool:
    """
    Запускает построение графа в фоновом потоке (неблокирующий вызов).

    Возвращает True, если задача успешно запущена.
    Возвращает False, если построение уже выполняется для этой сессии.
    """
    # Проверяем, не запущена ли уже задача для этой сессии
    if session_id in _graph_build_tasks:
        task = _graph_build_tasks[session_id]
        thread = task.get("thread")
        if thread and thread.is_alive():
            logger.warning(
                "Graph build already running for session %s, skipping.",
                session_id,
            )
            return False

    # Пытаемся захватить глобальную блокировку
    if not _build_lock.acquire(blocking=False):
        logger.warning(
            "Graph build lock is held by another session, cannot start for %s.",
            session_id,
        )
        return False

    def _worker() -> None:
        try:
            # Используем глобальный event loop для LightRAG
            # (избегаем ошибки "Lock bound to different event loop")
            res = _run_in_lightrag_loop(
                _build_lightrag_graph_for_session_async(session_id)
            )
            _graph_build_tasks[session_id] = {
                "result": res,
                "error": None,
                "done": True,
                "thread": None,
            }
            logger.info("Graph build completed for session %s", session_id)
        except Exception as e:
            logger.exception("Graph build failed for session %s: %s", session_id, e)
            _graph_build_tasks[session_id] = {
                "result": None,
                "error": str(e),
                "done": True,
                "thread": None,
            }
        finally:
            _build_lock.release()

    thread = threading.Thread(
        target=_worker,
        name=f"lightrag-graph-async-{session_id}",
        daemon=True,
    )

    _graph_build_tasks[session_id] = {
        "thread": thread,
        "done": False,
        "result": None,
        "error": None,
    }

    thread.start()
    logger.info("Started async graph build for session %s", session_id)
    return True


def get_graph_build_status(session_id: str) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    Проверяет статус построения графа для указанной сессии.

    Возвращает кортеж (is_done, summary_text, graph_html):
      - is_done=False: задача ещё выполняется (или не запущена)
      - is_done=True: задача завершена, результат в summary_text и graph_html
        (если была ошибка, summary_text содержит сообщение об ошибке, graph_html=None)

    После получения результата (is_done=True) задача удаляется из хранилища.
    """
    if session_id not in _graph_build_tasks:
        return (False, None, None)

    task = _graph_build_tasks[session_id]

    if not task.get("done"):
        # Задача ещё выполняется
        return (False, None, None)

    # Задача завершена — забираем результат и очищаем
    result = task.get("result")
    error = task.get("error")
    del _graph_build_tasks[session_id]

    if error:
        return (True, f"❌ Ошибка при построении графа: {error}", None)

    if result:
        summary_text, graph_html = result
        return (True, summary_text, graph_html)

    return (True, "Не удалось построить граф (неизвестная ошибка).", None)


def is_graph_building(session_id: str) -> bool:
    """
    Проверяет, выполняется ли сейчас построение графа для указанной сессии.
    """
    if session_id not in _graph_build_tasks:
        return False
    task = _graph_build_tasks[session_id]
    return not task.get("done", True)


__all__ = [
    "build_lightrag_graph_for_session",
    "start_graph_build_async",
    "get_graph_build_status",
    "is_graph_building",
]



