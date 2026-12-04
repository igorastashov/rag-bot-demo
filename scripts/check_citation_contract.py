"""Verify citation provenance independently of model output."""
from types import SimpleNamespace

from app.citations import verify


def check():
    text = "Значение в архиве −68,75 мм.\nШлюз K-9\nоткрыли во вторник. Партия 12 756 деталей."
    sources = [{"document_id": "archive", "text": text},
               {"document_id": "scan", "kind": "page", "page": 2, "layout": "Код K/9",
                "visual": "Событие пришлось на среду.", "text": "Событие пришлось на среду. Код K/9"}]
    aliases = {"archive":"D1", "scan":"D2"}
    def cite(n, alias, quote):
        return SimpleNamespace(source=n, doc_id=alias, quote=quote)
    quotes = verify([cite(1,"D1","шлюз K-9 открыли во вторник"),cite(2,"D2","Код K/9")], [1,2], sources, aliases)
    assert text[quotes[0]["start"]:quotes[0]["stop"]] == quotes[0]["quote"] == "Шлюз K-9\nоткрыли во вторник"
    assert quotes[1]["field"] == "layout"
    for entries, ids in [([], [1]), ([cite(1,"D2","Шлюз K-9")],[1]), ([cite(1,"D1","68,75")],[1]),
                         ([cite(1,"D1","−68")],[1]), ([cite(1,"D1","756 деталей")],[1]),
                         ([cite(1,"D1","Партия 12")],[1]), ([cite(2,"D2","Код K-9")],[2]),
                         ([cite(2,"D2","Событие пришлось на среду.")],[2]), ([cite(1,"D1","  ")],[1])]:
        try:
            verify(entries, ids, sources, aliases)
        except ValueError:
            continue
        raise AssertionError(entries)
    print("Verified quote coverage, original offsets, signs, source identity and visual provenance")


if __name__ == "__main__":
    check()
