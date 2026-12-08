"""Verify the final context and its trace when retrieval and the cross-encoder disagree."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app import passages, retrieval


def check_context_selection():
    # One handbook repeats its introduction across several chunks of a page.
    # A separate document uses that same page number for a measurement record.
    records = [
        ("handbook", 0, 3, "Освещённость сцены меняется в течение концерта."),
        ("handbook", 1, 3, "Освещение проверяют при настройке приборов."),
        ("handbook", 2, 3, "Перед выступлением уровень света проверяют ещё раз."),
        ("log", 0, 3, "Замер после настройки. Ряд Б, центр, 420 лк."),
        ("handbook", 3, 4, "Схема размещения прибора в зале."),
        ("log", 1, 6, "Модель и серийный номер люксметра."),
    ]
    fused_order = [2, 3, 1, 4, 5, 0]
    cross_order = [0, 1, 2, 4, 5, 3]
    by_body = {records[n][3]: len(records)-rank for rank,n in enumerate(cross_order)}
    hits = []
    for rank, record_index in enumerate(fused_order):
        doc, seq, page, body = records[record_index]
        hits.append({"doc": doc, "seq": seq, "page": page, "body": body, "score": rank,
                     "start": -1, "stop": -1, "matches": [], "matched_terms": []})
    with TemporaryDirectory() as work, ExitStack() as scoped:
        scoped.enter_context(patch.object(passages, "folder", lambda sid: Path(work)/sid))
        names = {"handbook": "Инструкция", "log": "Журнал измерений"}
        for doc in names:
            passages.publish("lab", doc, [(body, doc, seq, page, seq*200, seq*200+len(body))
                                          for d,seq,page,body in records if d == doc])
        scoped.enter_context(patch.object(retrieval, "encode_texts", return_value=[[0.0]]))
        scoped.enter_context(patch.object(retrieval, "_semantic", return_value=("l2", [hits])))
        scoped.enter_context(patch.object(passages, "bm25", return_value=hits))
        scoped.enter_context(patch.object(retrieval.reranker, "score_passages",
                                          side_effect=lambda q,bodies: ([by_body[b] for b in bodies], "cpu")))
        trace = retrieval.Trace(lambda event: None)
        results = retrieval.retrieve("lab", "Какая освещённость в зале?", [], names, trace, 3, local_only=True)
    assert [body for _,body in results] == [records[n][3] for n in (0, 4, 3)]
    rows = trace.steps["rerank"]["hits"]
    chosen = [r for r in rows if r["selected"]]
    assert [r["text"] for r in chosen] == [body for _,body in results]
    assert [(r["rrf_rank"], r["rank"], r["selection_rank"], r["selection_reason"]) for r in chosen] == [
        (6, 1, 1, "rank"), (4, 4, 2, "coverage"), (2, 6, 3, "fusion")]
    assert all(r["search"]["channels"] == ["bm25", "vector"] for r in chosen)
    assert [r["rank"] for r in rows] == list(range(1, len(records)+1))


def check_source_shapes():
    ids = list(range(4))
    fused = [2, 3, 0, 1]
    candidates = {n: {"doc": "only", "seq": n, "page": 7} for n in ids}
    pick = lambda limit: list(retrieval._select_context(ids, fused, candidates, limit))
    assert pick(2) == [0, 1]  # Several chunks remain eligible when only one page exists.
    assert pick(0) == [] and pick(1) == [0] and pick(8) == ids
    for row in candidates.values():
        row["page"] = None
    assert pick(2) == [0, 2]  # Unpaged texts keep independently ranked chunks.
    for row in candidates.values():
        row.update(page=7, table_row=True)
    assert pick(2) == [0, 2]  # Structured rows keep their individual cell evidence.


if __name__ == "__main__":
    check_context_selection()
    check_source_shapes()
    print("Independent context, cross-encoder leader, RRF coverage and retained ranks: OK")
