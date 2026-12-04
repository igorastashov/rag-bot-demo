"""Page headings used to distinguish a base table from a special-case appendix."""
from functools import lru_cache
import re

from . import passages


@lru_cache(maxsize=128)
def outline(sid, doc):
    pages, sections = {}, {}
    with passages.index(sid) as db:
        rows = db.execute("SELECT page,body FROM passages WHERE doc=? AND page IS NOT NULL "
                          "ORDER BY CAST(page AS INTEGER),CAST(seq AS INTEGER)", (doc,))
        for page, text in rows:
            page = int(page)
            if page not in pages and len(pages) < 60:
                pages[page] = " ".join(text.split())[:225]
            m = re.search(r"(?im)^\s*(?:приложение|appendix)\s+([0-9А-ЯA-Z]+)\s*$", text)
            if m:
                lines = text[m.end():].strip().splitlines()[:5]
                sections[page] = {"номер": m[1], "начало PDF": page,
                                  "заголовок": " ".join(lines)[:220]}
    return pages, sections


def section_at(sections, page):
    return next((section for start, section in reversed(sections.items()) if page and start <= page), None)


_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def _number_key(token):
    whole, _, fraction = token.replace(",", ".").partition(".")
    return whole.lstrip("0") + "." + fraction.rstrip("0")


def locate_numbers(sid, doc, question):
    """Short, verbatim navigation hints for questions containing several numerical selectors."""
    selectors = {}
    for token in _NUMBER.findall(question):
        selectors.setdefault(_number_key(token), token.replace(",", "."))
    if not 2 <= len(selectors) <= 6:
        return {}
    best = {}
    with passages.index(sid) as db:
        rows = db.execute("SELECT page,body FROM passages WHERE doc=? AND page IS NOT NULL "
                          "ORDER BY CAST(page AS INTEGER),CAST(seq AS INTEGER) LIMIT 500", (doc,))
        for page, body in rows:
            latest = {}
            for token in _NUMBER.finditer(body):
                key = _number_key(token[0])
                if key not in selectors:
                    continue
                latest[key] = (token.start(), token[0].replace(",", ".") == selectors[key])
                if len(latest) != len(selectors):
                    continue
                positions = [latest[k][0] for k in selectors]
                start, end = min(positions), token.end()
                # Prefer the printed selectors in question order. A rounded
                # measurement elsewhere on the page can share a numeric value.
                score = (sum(not exact for _, exact in latest.values()), positions != sorted(positions), end - start)
                if end - start > 220 or (page in best and score >= best[page][0]):
                    continue
                left = max(start - 52, body.rfind("\n", 0, start) + 1, 0)
                newline = body.find("\n", end)
                right = min(end + 85, newline if newline >= 0 else len(body))
                best[page] = (score, body[left:right])
    return {int(page): text for page, (_, text) in
            sorted(best.items(), key=lambda item: item[1][0])[:6]}
