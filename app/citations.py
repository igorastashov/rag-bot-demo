"""Verify quotations against the actual evidence supplied to the agent."""
import re


def _literal(quote, text):
    words = quote.split()
    if not words:
        return None
    pattern = r"\s+".join(map(re.escape, words))
    if words[0][0].isalnum():
        pattern = r"(?<![\w+−±–/\-])" + pattern
    if words[-1][-1].isalnum():
        pattern += r"(?![\w/\-])"
    found = None
    for match in re.finditer(pattern, text, re.I):
        start, stop = match.span()
        if words[0][0].isdigit():
            before = text[:start]
            if re.search(r"(?:[+−±–-][^\S\n]*|\d[.,])$", before):
                continue
            if re.search(r"\d[ \u00a0\u202f]$", before) and re.match(r"\d{3}(?!\d)", text[start:]):
                continue
        if words[-1][-1].isdigit() and re.match(r"(?:[.,]\d|[ \u00a0\u202f]\d{3}(?!\d))", text[stop:]):
            continue
        if found is not None:
            raise ValueError("Цитата повторяется в источнике. Добавьте соседние слова.")
        found = match
    return found


def verify(citations, linked, sources, aliases, *, operand_quotes=()):
    used = set(linked)
    if any(n < 1 or n > len(sources) for n in used):
        raise ValueError("Исправьте номер источника в ответе.")
    verified = [q for q in operand_quotes if q["source"] in used]
    for citation in citations:
        n = citation.source
        if n not in used:
            continue
        src = sources[n-1]
        if citation.doc_id != aliases[src["document_id"]]:
            raise ValueError(f"Уточните документ для цитаты [{n}].")
        # A generated visual description cannot corroborate its own claims.
        fields = ("table","layout") if src.get("kind") == "page" else ("text",)
        for field in fields:
            match = _literal(citation.quote, src.get(field) or "")
            if match is not None:
                break
        else:
            raise ValueError(f"Цитата [{n}] не найдена дословно. Скопируйте подтверждающую строку из источника.")
        record = {"source": n, "doc_id": src["document_id"], "page": src.get("page"),
                  "quote": match.group(), "field": field, "start": match.start(), "stop": match.end()}
        if record not in verified:
            verified.append(record)
    missing = used - {item["source"] for item in verified}
    if missing:
        raise ValueError("Добавьте дословную цитату для каждой ссылки: " + ", ".join(map(str, sorted(missing))))
    return verified


def stated_facts(facts, answer):
    """Optional graph facts must be expressible in their cited answer passage."""
    passages = re.split(r"\n|(?<=[.!?;])\s+(?=[^\s\[])", answer)
    declared = []
    for fact in facts:
        terms = [r"(?<!\w)" + r"\s+".join(map(re.escape, term.split())) + r"(?!\w)"
                 for term in (fact.subject, fact.relation, fact.object)]
        for passage in passages:
            body = re.sub(r"\[\d+\]", "", passage)
            if f"[{fact.source}]" in passage and all(re.search(term,body,re.I) for term in terms):
                declared.append(fact.model_dump())
                break
    return declared
