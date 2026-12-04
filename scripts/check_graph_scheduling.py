"""Verify bounded concurrent graph builds, exact evidence, and cache ownership."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import sleep
from unittest.mock import patch

from app import document_graph as graph, jobs


def document(owner):
    pages = [("Инженер " + owner + " подтвердил узел " + str(i) + ". ") * 430 for i in range(1, 15)]
    offset = 0
    chunks = []
    for i, page in enumerate(pages):
        chunks.append({"seq": i, "page": i + 1, "start": offset, "stop": offset + len(page)})
        offset += len(page) + 2
    return {"text": "\n\n".join(pages), "chunks": chunks}


def check(root):
    owners = ["A", "B", "C"]
    docs = {owner: document(owner) for owner in owners}
    for owner in owners:
        # Deliberately give separate workspaces the same document key.
        path = root / owner / "same"
        path.mkdir(parents=True)
        (path / "extracted.txt").write_text(docs[owner]["text"], encoding="utf-8")

    started, release, second_build_ready = Event(), Event(), Event()
    guard = Lock()
    active = peak = 0
    order = []

    def extract(messages, schema, **_options):
        nonlocal active, peak
        owner, number = re.search(r"Инженер ([ABC]) подтвердил узел (\d+)", messages[-1]["content"]).groups()
        with guard:
            order.append(owner)
            active += 1
            peak = max(active, peak)
            if active == graph.GRAPH_LLM_WORKERS:
                started.set()
        try:
            assert release.wait(8), "Timed out waiting for the first wave"
            sleep(.01)
            return schema(relations=[dict(source=owner, target=number, relation="подтвердил", first=1, last=1)])
        finally:
            with guard:
                active -= 1

    def build(owner):
        def progress(stage, done=0, total=0, detail=""):
            if owner == "B" and stage == "graph_blocks" and done == 0:
                second_build_ready.set()
            if done:
                facts = json.loads(detail)["facts"]
                assert 0 < len(facts) <= 12
                assert all(f["source"]["name"] == owner for f in facts)
                assert all(f["source"]["anchors"] == [docs[owner]["text"][slice(*f["source"]["span"])]]
                           for f in facts)
        doc = docs[owner]
        _, result = graph.build_document_graph(owner, [("same", owner, doc["text"])], progress)
        refs = [r for edge in result["edges"] for f in edge["facts"] for r in f["sources"]]
        assert len(refs) == len(list(graph._blocks(doc)))
        for ref in refs:
            start, stop = ref["span"]
            chunk = doc["chunks"][ref["page"] - 1]
            assert chunk["start"] <= start < stop <= chunk["stop"]
            assert ref["anchors"] == [doc["text"][start:stop]]
            assert ref["name"] == owner and f"Инженер {owner}" in ref["anchors"][0]
        return result

    with patch.object(graph.passages, "folder", side_effect=lambda sid: root / sid), \
            patch.object(graph.passages, "read_document", side_effect=lambda sid, key: docs[sid]), \
            patch.object(graph, "structured", extract), ThreadPoolExecutor(2) as callers:
        first = callers.submit(build, "A")
        try:
            assert started.wait(8)
            second = callers.submit(build, "B")
            assert second_build_ready.wait(8)
        finally:
            release.set()
        first.result()
        second.result()
        assert peak == graph.GRAPH_LLM_WORKERS
        assert order.index("B") < len(order) - 1 - order[::-1].index("A")
        same_owner = [callers.submit(build, "C") for _ in range(2)]
        assert same_owner[0].result() == same_owner[1].result()
        expected = {owner: len(list(graph._blocks(doc))) for owner, doc in docs.items()}
        assert Counter(order) == expected

        assert graph.large_graph_on_disk("A", ["same"])
        for key in ["p1", "p2"]:
            folder = root / "A" / key
            folder.mkdir()
            (folder / "extracted.txt").write_text("ы" * graph.BLOCK_CHARS, encoding="utf-8")
        assert not graph.large_graph_on_disk("A", ["p1", "p2"])
        with (root / "A" / "p2" / "extracted.txt").open("a", encoding="utf-8") as file:
            file.write("я")
        assert graph.large_graph_on_disk("A", ["p1", "p2"])

        with patch.object(jobs, "folder", root), patch.object(jobs, "large_graph_workers") as large, \
                patch.object(jobs, "graph_worker") as light, patch.dict(os.environ, {"GRAPH_BACKEND": "lightrag"}):
            def submit(job_id, ids):
                (root / (job_id + ".input")).write_text(json.dumps({"ids": ids}), encoding="utf-8")
                row = {"kind": "graph", "id": job_id, "session": "A"}
                jobs._dispatch(row)
                return row
            small_row = submit("small", ["p1"])
            big_row = submit("large", ["p1", "p2"])
            large.submit.assert_called_once_with(jobs._run, big_row)
            light.submit.assert_called_once_with(jobs._run, small_row)
            with patch.dict(os.environ, {"GRAPH_BACKEND": "simple"}):
                simple_row = submit("simple", ["p1", "p2"])
            light.submit.assert_called_with(jobs._run, simple_row)

    with patch.object(jobs.workspace, "root", root/"jobs-db"), patch.object(jobs, "list_documents", return_value=[]):
        anchor = jobs.workspace.initialize()
        try:
            facts = [{"text": "Подтверждённая связь", "source": {"name": "A", "page": 2}}]
            with jobs.workspace.database(write=True) as db:
                db.execute("INSERT INTO jobs(id,session,kind,signature,name,stage,done,total,detail) "
                           "VALUES('demo','A','graph','own','Граф','graph_blocks',1,12,?)",
                           (json.dumps({"facts":facts}),))
            assert jobs.activity("A")["jobs"][0]["detail"] == ""
            assert jobs.graph_preview("A", "demo") == facts
            try:
                jobs.graph_preview("B", "demo")
            except KeyError:
                pass
            else:
                raise AssertionError("Another session received the graph preview")
        finally:
            anchor.close()
    print(f"Overlapping sessions, {peak} simultaneous graph calls, complete sources and cache reuse verified.")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        check(Path(directory))
