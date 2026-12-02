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
