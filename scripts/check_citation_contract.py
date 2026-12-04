"""Verify citation provenance independently of model output."""
from types import SimpleNamespace

from app.citations import verify
from app.citation_repair import QuoteSelection,repair


def check():
    text = "Значение в архиве −68,75 мм.\nШлюз K-9\nоткрыли во вторник. Партия 12 756 деталей."
    sources = [{"document_id": "archive", "text": text},
               {"document_id": "scan", "kind": "page", "page": 2, "layout": "Код K/9", "table":"Позиция | 80",
                "visual": "Событие пришлось на среду.", "text": "Событие пришлось на среду. Код K/9"}]
    aliases = {"archive":"D1", "scan":"D2"}
    def cite(n, alias, quote):
        return SimpleNamespace(source=n, doc_id=alias, quote=quote)
    quotes = verify([cite(1,"D1","шлюз K-9 открыли во вторник"),cite(2,"D2","Код K/9")], [1,2], sources, aliases)
    assert text[quotes[0]["start"]:quotes[0]["stop"]] == quotes[0]["quote"] == "Шлюз K-9\nоткрыли во вторник"
    assert quotes[1]["field"] == "layout"
    located = verify([cite(2,"D2","Позиция | 80"), cite(2,"D2","Код K/9")], [2], sources, aliases)
    assert [q["field"] for q in located] == ["table","layout"]
    def choose(*args,**kwargs):
        return QuoteSelection(passages=[dict(source=2,field="table",first=1,last=1)])
    confirmed = cite(1,"D1","Шлюз K-9")
    invalid = cite(2,"D2","Отсутствующая строка")
    amended,links,_,_=repair("Шлюз [1][2].",[1,2],[confirmed,invalid],sources,aliases,"?",None)
    assert amended=="Шлюз [1]." and links==[1]
    amended,links,_,quotes=repair("Шлюз [1]. Позиция [2].",[1,2],[confirmed,invalid],sources,aliases,"?",choose)
    assert links==[1,2] and quotes[-1]["field"]=="table" and quotes[-1]["quote"]=="Позиция | 80"
    try:
        repair("Позиция [2].",[2],[invalid],sources,aliases,"?",lambda *a,**kw:QuoteSelection(passages=[]))
    except ValueError:
        pass
    else:
        raise AssertionError("A claim lost its only reference.")
    # Only an inline reference can contribute evidence. A spare citation, real or
    # invented, cannot block a grounded answer or supply a missing linked quote.
    extras = [cite(2,"D2","Код K/9"), cite(19,"D1","непроверенный источник")]
    assert verify([cite(1,"D1","Шлюз K-9"), *extras], [1], sources, aliases) == [
        {"source":1, "doc_id":"archive", "page":None, "quote":"Шлюз K-9",
         "field":"text", "start":text.index("Шлюз"), "stop":text.index("Шлюз")+len("Шлюз K-9")}]
    for entries, ids in [([], [1]), ([cite(1,"D2","Шлюз K-9")],[1]), ([cite(1,"D1","68,75")],[1]),
                         (extras, [1]), ([cite(1,"D1","выдумано"), *extras], [1]), (extras, [0]), (extras, [19]),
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
