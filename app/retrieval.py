"""Fixed retrieval sequence. Each visible event is emitted by the operation it describes."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import re
from time import monotonic

from . import lexical, passages, reranker
from .embedder import encode_texts
from .llm_client import chat
from .vector_store import get_collection


log = logging.getLogger(__name__)
SEARCH_K = 8
RERANK_K = 10
search_pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="retrieval")


class Trace:
    def __init__(self, emit):
        self.emit = emit
        self.steps = {}
        self.starts = {}

    def start(self, key, title, detail="", **data):
        self.starts[key] = monotonic()
        self.steps[key] = {"id": key, "title": title, "detail": detail, "status": "active", **data}
        self.emit(self.steps[key].copy())

    def update(self, key, **data):
        self.steps[key].update(data)
        self.emit(self.steps[key].copy())

    def finish(self, key, detail, **data):
        step = self.steps[key]
        step.update(status="done", detail=detail, ms=round((monotonic() - self.starts[key]) * 1000), **data)
        self.emit(step.copy())


def _model_json(instruction, payload, tokens, expected):
    raw = chat([{"role": "system", "content": instruction},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
               temperature=0, max_tokens=tokens, enable_thinking=False, timeout=45)
    match = re.search(r"\{[\s\S]*\}" if expected is dict else r"\[[\s\S]*\]", raw)
    values = json.loads(match.group()) if match else None
    if not isinstance(values, expected):
        raise ValueError(f"Expected JSON {expected.__name__}")
    return values


def _semantic(sid, docs, vectors):
    collection = get_collection(sid)
    config = getattr(collection, "configuration", {}) or {}
    metric = (config.get("hnsw") or config.get("spann") or {}).get("space") or (collection.metadata or {}).get("hnsw:space", "l2")
    found = collection.query(query_embeddings=vectors, where={"document_id": {"$in": list(docs)}},
                             n_results=SEARCH_K, include=["metadatas", "distances", "documents"])
    groups = []
    with passages.index(sid) as db:
        for metas, scores, texts in zip(found["metadatas"], found["distances"], found["documents"]):
            hits = []
            for m, score, text in zip(metas, scores, texts):
                hit = {"doc":m["document_id"], "seq":m["chunk_index"], "page":m.get("page"),
                       "body":text, "score":score}
                if m.get("table_row"):
                    if not db.execute("SELECT 1 FROM docling_rows WHERE doc=? AND seq=?",
                                      (hit["doc"],hit["seq"])).fetchone():
                        continue
                    hit["table_row"] = True
                hits.append(hit)
            groups.append(hits)
    return metric, groups


def _ref(hit, names, span, origins, matches=()):
    sources = sorted(origins, key=lambda o: (o["channel"], o.get("query_number", 0)))
    ref = {"document_id": hit["doc"], "chunk_index": hit["seq"], "page": hit.get("page"),
           "name": names[hit["doc"]], "kind": "search", "text": hit["body"],
           "preview": hit["body"][:180], "search": {
               "channels": sorted({o["channel"] for o in sources}), "origins": sources, "matches": list(matches)}}
    if span:
        ref["span"] = span
    if hit.get("table_row"):
        ref["table_row"] = True
    return ref


def _select_context(reranked, fused, candidates, k):
    """Keep the leading cross-encoder hit and an independent leading fusion result.

    Paged text expands to page context. Unpaged text and extracted table rows
    remain separate passages, even if several rows cite one physical page.
    """
    def unit(key):
        hit = candidates[key]
        if hit.get("page") is not None and not hit.get("table_row"):
            return (hit["doc"], "page", hit["page"])
        return (hit["doc"], "chunk", hit["seq"])

    if not reranked or k <= 0:
        return {}
    if len(reranked) <= k:
        return dict.fromkeys(reranked, "rank")
    first = reranked[0]
    chosen = {first: "rank"}
    covered = {unit(first)}
    for key in fused[:k]:
        if k > 1 and unit(key) not in covered:
            chosen[key] = "fusion"
            covered.add(unit(key))
            break
    for key in reranked:
        if len(chosen) == k:
            break
        if unit(key) not in covered:
            chosen[key] = "coverage"
            covered.add(unit(key))
    for key in reranked:
        if len(chosen) == k:
            break
        chosen.setdefault(key, "rank")
    # Present the retained passages in cross-encoder order.
    return {key: chosen[key] for key in reranked if key in chosen}


def retrieve(sid, question, history, names, trace, k, original_question=None, *, local_only=False, expansion=None):
    detail = "Используем исходный вопрос" if local_only else (
        "Используем формулировки агента" if expansion is not None else "Подбираем варианты вопроса")
    trace.start("queries", "Поисковые формулировки", detail)
    queries = [question]
    words = []
    try:
        all_fit = not local_only and passages.fits_result_limit(sid, names, min(k, SEARCH_K))
        if local_only or all_fit:
            expansion = {}
        elif expansion is None:
            expansion = _model_json(
                "Составь до двух коротких самостоятельных поисковых запросов по вопросу пользователя. "
                "Выдели дословные цитаты, имена, предметные термины, числа и обозначения, полезные для поиска. "
                "Сохраняй смысл, не придумывай значения. Верни только JSON с двумя массивами строк: queries и terms.",
                {"предыдущие вопросы": [m.content[:512] for m in history if m.role == "user"][-2:],
                 "вопрос пользователя": original_question or question, "задача поиска": question}, 400, dict)
        alternatives, proposed = expansion.get("queries", []), expansion.get("terms", [])
        if not isinstance(alternatives, list) or not isinstance(proposed, list):
            raise ValueError("Expected query and term lists")
        for q in alternatives:
            if isinstance(q, str) and 0 < len(q.strip()) <= 320 and q.strip().casefold() not in [v.casefold() for v in queries]:
                queries.append(q.strip())
            if len(queries) == 3:
                break
        words = [v for v in proposed if isinstance(v, str) and 0 < len(v) <= 160][:30]
        note = ("Достаточно исходного запроса: все фрагменты помещаются в выдачу"
                if all_fit else f"В поиске формулировок: {len(queries)}")
    except Exception:
        log.warning("Query expansion unavailable", exc_info=True)
        note = "Использован исходный вопрос · переформулирование недоступно"
    trace.finish("queries", "Поиск по исходному вопросу" if local_only else note, queries=queries)
    # Keep the user's terms even when the planner or expansion omitted them.
    originals = [original_question or question, *queries]
    available_terms = lexical.query_terms(originals)
    # Extracted terms have to be present in the original or an actual search
    # formulation. A generated list must not introduce a fabricated part number.
    required = lexical.query_terms([original_question or question, question])
    identified = [key for key in lexical.query_terms(words) if key in available_terms]
    chosen = dict.fromkeys([*required, *(identified or available_terms)])
    terms = {key: available_terms[key] for key in chosen
             if key in required or not any(c.isdigit() for c in key)}
    phrases = lexical.exact_phrases(originals, words)
    passages.ensure(sid, names)
    trace.start("vectors", "По смыслу", "Готовим векторы поисковых формулировок")
    vectors = encode_texts(queries)
    trace.finish("vectors", f"Векторов: {len(vectors)} · размерность: {len(vectors[0])}",
                 vector_count=len(vectors), dimension=len(vectors[0]))
    trace.start("semantic", "По смыслу", "Ищем близкие фрагменты")
    trace.start("lexical", "По словам", "Ищем совпадения слов и обозначений")
    tasks = {search_pool.submit(_semantic, sid, names, vectors): "semantic",
             search_pool.submit(passages.bm25, sid, list(names), terms, SEARCH_K, phrases): "lexical"}
    candidates, origins, matches, spans = {}, {}, {}, {}
    for future in as_completed(tasks):
        method = tasks[future]
        if method == "semantic":
            metric, groups = future.result()
            spans.update(passages.chunk_spans(sid, groups))
        else:
            metric, groups = "bm25", [future.result()]
        display = []
        for number, hits in enumerate(groups, 1):
            ranked = []
            for rank, hit in enumerate(hits, 1):
                key = (hit["doc"], hit["seq"])
                candidates[key] = hit
                origin = {"channel": "bm25" if method == "lexical" else "vector",
                          "rank": rank, "metric": metric, "score": hit["score"]}
                if method == "semantic":
                    origin["query_number"] = number
                else:
                    matches[key] = hit["matches"]
                    if hit["start"] >= 0:
                        spans[key] = [hit["start"], hit["stop"]]
                origins.setdefault(key, []).append(origin)
                ref = _ref(hit, names, spans.get(key), [origin], hit.get("matches", ()))
                if method == "lexical":
                    ref["search"]["matched_terms"] = hit["matched_terms"]
                ranked.append({**ref, "score": hit["score"], "rank": rank})
            group = {"hits": ranked}
            if method == "lexical":
                group["terms"] = [*phrases, *terms]
                group["labels"] = lexical.display_terms(originals)
            else:
                group["query"] = queries[number - 1]
            display.append(group)
        unique = len({(h["doc"], h["seq"]) for group in groups for h in group})
        trace.finish(method, f"Найдено разных фрагментов: {unique}", groups=display, metric=metric)

    trace.start("fusion", "Объединение результатов")
    weights = {key: sum(1 / (60 + o["rank"]) for o in sorted(rows, key=lambda o:(o["channel"], o.get("query_number", 0))))
               for key, rows in origins.items()}
    ranked = sorted(weights, key=lambda key: (-weights[key], key))
    shortlist = ranked[:RERANK_K]
    merged = {key: _ref(candidates[key], names, spans.get(key), origins[key], matches.get(key, ())) for key in ranked}
    trace.finish("fusion", f"Уникальных: {len(ranked)} · на повторный отбор: {len(shortlist)}",
                 metric="rrf", hits=[{**merged[key], "score": weights[key], "rank": i} for i, key in enumerate(ranked, 1)])
    trace.start("rerank", "Повторный отбор", "Сравниваем вопрос с каждым фрагментом")
    rrf_positions = {key: i for i, key in enumerate(shortlist, 1)}
    logits, device = {}, None
    note = ""
    if shortlist:
        try:
            values, device = reranker.score_passages(question, [candidates[key]["body"] for key in shortlist])
            logits = dict(zip(shortlist, values, strict=True))
            shortlist = sorted(shortlist, key=lambda key: -logits[key])
        except Exception:
            log.warning("Cross-encoder unavailable", exc_info=True)
            note = " · позиции по объединённой выдаче"
    selected = _select_context(shortlist, ranked[:RERANK_K], candidates, k)
    selected_positions = {key: i for i, key in enumerate(selected, 1)}
    trace.finish("rerank", f"Отобрано {len(selected)} из {len(shortlist)}{note}",
                 metric="cross_encoder" if logits else "rrf", device=device,
                 model=reranker.MODEL if logits else None,
                 hits=[{**merged[key], "rrf_rank": rrf_positions[key], "rank": i, "selected": key in selected,
                        **({"selection_rank": selected_positions[key], "selection_reason": selected[key]} if key in selected else {}),
                        **({"score": logits[key]} if key in logits else {"score": weights[key]})}
                       for i, key in enumerate(shortlist, 1)])
    selected_hits = [candidates[key] for key in selected]
    complete = passages.complete_rows(sid, selected_hits)
    results = []
    for hit in selected_hits:
        key = (hit["doc"], hit["seq"])
        ref, body = dict(merged[key]), hit["body"]
        if key in complete:
            ref["context_span"], body = complete[key]
            ref["preview"] = body[:140]
        results.append((ref, body))
    return results
