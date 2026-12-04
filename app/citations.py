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


def verify(citations, linked, sources, aliases):
    used = set(linked)
    if any(n < 1 or n > len(sources) for n in used):
        raise ValueError("Исправьте номер источника в ответе.")
    verified = []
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
        verified.append({"source": n, "doc_id": src["document_id"], "page": src.get("page"),
                         "quote": match.group(), "field": field, "start": match.start(), "stop": match.end()})
    missing = used - {item["source"] for item in verified}
    if missing:
        raise ValueError("Добавьте дословную цитату для каждой ссылки: " + ", ".join(map(str, sorted(missing))))
    return verified
