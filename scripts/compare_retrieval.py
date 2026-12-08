"""Малый контрольный набор для сравнения поисковой выдачи. Запуск внутри Docker с моделью приложения."""

import re
import sqlite3

import chromadb

from app.embedder import encode_texts


PASSAGES = {
    "K1": "Заявка КД-741-Б. Решение по заявке — заменить регулятор давления.",
    "K2": "Заявка КД-714-Б. Решение по заявке — заменить входной фильтр.",
    "K3": "Заявка КД-741-В. Исполнитель проверил регулятор и продлил наблюдение.",
    "K4": "Заявка КД-714-В. Исполнитель отменил осмотр после звонка.",
    "S1": "При пропадании питания насос переключается на аккумуляторный блок.",
    "S2": "При перегреве насос выключается до остывания корпуса.",
    "S3": "Перед ремонтом электрики техник отключает резервный генератор.",
    "G1": "Проект «Ладога» сопровождает отдел «Маяк».",
    "G2": "Руководитель отдела «Маяк» — Анна Юдина.",
    "G3": "Проект «Селигер» сопровождает отдел «Вектор».",
    "G4": "Руководитель отдела «Вектор» — Иван Дёмин.",
}

# Для ответа на последний вопрос нужны оба факта.
CASES = [
    ("Точный номер", "Какое решение по заявке КД-741-Б?", {"K1"}),
    ("Перефразирование", "Откуда помпа возьмёт энергию, если исчезнет электричество?", {"S1"}),
    ("Словоформы", "Кто руководит Маяком?", {"G2"}),
    ("Два перехода", "Кто возглавляет подразделение, сопровождающее проект Ладога?", {"G1", "G2"}),
]


def compare() -> None:
    ids = list(PASSAGES)
    passages = list(PASSAGES.values())
    questions = [question for _, question, _ in CASES]
    vectors = encode_texts(passages + questions)
    dense = chromadb.EphemeralClient().create_collection("evaluation")
    dense.add(ids=ids, documents=passages, embeddings=vectors[:len(passages)])
    candidates = dense.query(query_embeddings=vectors[len(passages):], n_results=5)["ids"]
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE VIRTUAL TABLE passages USING fts5(id UNINDEXED, text)")
        db.executemany("INSERT INTO passages(id, text) VALUES (?, ?)", PASSAGES.items())
        for (name, question, needed), semantic in zip(CASES, candidates):
            query = " OR ".join(f'"{token}"' for token in re.findall(r"\w+", question))
            lexical = [row[0] for row in db.execute(
                "SELECT id FROM passages WHERE passages MATCH ? ORDER BY bm25(passages), id LIMIT 5",
                (query,),
            )]
            scores = {}
            for ranking in (semantic, lexical):
                for rank, item in enumerate(ranking, 1):
                    scores[item] = scores.get(item, 0) + 1 / (60 + rank)
            fused = sorted(scores, key=lambda item: (-scores[item], item))
            print(f"{name} | требуются {', '.join(sorted(needed))} | {question}")
            for method, ranking in (("BGE-M3", semantic), ("BM25", lexical), ("RRF", fused)):
                top = ranking[:3]
                print(f"  {method}: {', '.join(top) or '—'}  ({len(needed.intersection(top))}/{len(needed)})")


if __name__ == "__main__":
    compare()
