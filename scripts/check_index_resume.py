"""Interrupt an upload between durable batches and verify the restored index."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app import document_ingestion as ingestion


class Index:
    def __init__(self):
        self.rows = {}
        self.written = []

    def write(self, texts, metadata, session, *, ids):
        assert session == "resume-test"
        self.written.extend(ids)
        self.rows.update(zip(ids, zip(texts, metadata)))

    def get(self, *, ids, include):
        present = [key for key in reversed(ids) if key in self.rows]
        return {"ids": present, "documents": [self.rows[key][0] for key in present],
                "metadatas": [self.rows[key][1] for key in present]}


def check():
    index = Index()
    text = ("Синтетический журнал измерений. " * 2200).encode()
    def interrupt(stage, done=0, total=0):
        if stage == "index" and done == 9:
            raise SystemExit

    with TemporaryDirectory() as folder, patch.object(ingestion, "_session_folder", return_value=Path(folder)), \
         patch.object(ingestion, "get_collection", return_value=index), \
         patch.object(ingestion, "add_documents", side_effect=index.write), \
         patch.object(ingestion.passages, "index_words") as words, patch.object(ingestion.passages, "publish") as publish:
        try:
            ingestion.ingest_document("resume-test", text, "замеры.txt", interrupt)
        except SystemExit:
            pass
        assert len(index.rows) == 9 and not ingestion.list_documents("resume-test")
        publish.assert_not_called()
        missing, stale = index.written[:2]
        del index.rows[missing]
        index.rows[stale] = ("другой текст", index.rows[stale][1])
        untouched = set(index.rows) - {stale}
        index.written.clear()
        progress = []
        doc = ingestion.ingest_document("resume-test", text, "замеры.txt", lambda *event: progress.append(event))
        counts = [done for stage, done, total in progress if stage == "index"]
        assert counts[0] == len(untouched) and counts[-1] == doc.chunks
        assert not untouched.intersection(index.written)
        assert missing in index.written and stale in index.written
        assert len(index.rows) == doc.chunks and ingestion.list_documents("resume-test") == [doc]
        publish.assert_called_once()
        words.assert_called_once_with("resume-test", doc.id)
    print("Interrupted upload resumed with every fragment and its original metadata.")


if __name__ == "__main__":
    check()
