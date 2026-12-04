"""Russian lexical terms, including the exact offsets used for source highlighting."""
from functools import lru_cache
import re

from pymorphy3 import MorphAnalyzer


_LETTERS = r"[^\W\d_]"
_WORD = rf"(?:[^\W_]|(?<={_LETTERS})[\x02\xad](?:\r?\n)?(?={_LETTERS})|(?<={_LETTERS})-\r?\n(?={_LETTERS}))+"
_SIGN = r"(?:(?<![\w])[-+−](?=\d))?"
_TOKEN = re.compile(
    rf"{_SIGN}(?:\d{{1,3}}(?:[ \u00a0\u202f]\d{{3}})+(?:[.,]\d+)?(?!\w)|"
    rf"{_WORD}(?:[-‐‑‒–—_./×](?=[^\W_]){_WORD}|(?<=\d),(?=\d)\d+)*)"
)
_BREAK = re.compile(r"[\x02\xad](?:\r?\n)?|-\r?\n")
_DASHES = str.maketrans("‐‑‒–—", "-----")
_QUOTED = re.compile(r"«([^»\n]{1,200})»|“([^”\n]{1,200})”|\"([^\"\n]{1,200})\"")
_STOP = set(("а без бы был быть в во для до и из или к как какой который ли на не о об от по "
             "при с со у что это этот чем the of is a an and to in for").split())


@lru_cache(maxsize=1)
def _morph():
    return MorphAnalyzer(lang="ru")


def _surface(s):
    spelling = _BREAK.sub("", s).casefold().translate(_DASHES)
    if "-\n" in s or "-\r\n" in s:
        hyphenated = re.sub(r"-\r?\n", "-", s).casefold()
        if _morph().word_is_known(hyphenated) and not _morph().word_is_known(spelling):
            spelling = hyphenated
    return spelling.replace("ё", "е")


@lru_cache(maxsize=65000)
def _forms(surface):
    if "-\n" in surface or "-\r\n" in surface:
        # A PDF line break may split a word or follow a real compound hyphen.
        joined = re.sub(r"-\r?\n", "", surface)
        hyphenated = re.sub(r"-\r?\n", "-", surface)
        return tuple(dict.fromkeys((*_forms(joined), *_forms(hyphenated))))
    spelling = _BREAK.sub("", surface).casefold().translate(_DASHES)
    word = spelling.replace("ё", "е")
    if re.fullmatch(r"[а-я]+(?:-[а-я]+)*", word):
        parses = _morph().parse(spelling)
        if surface.isupper() and (not parses[0].is_known or any("Abbr" in p.tag and p.normal_form == word for p in parses)):
            return (word,)
        # Retain dictionary homonyms, e.g. «стали» may be a noun or a verb.
        # For an unknown proper name use the best prediction and its exact form.
        lemmas = (p.normal_form.replace("ё", "е") for p in parses if p.is_known)
        forms = list(dict.fromkeys(lemmas)) or [parses[0].normal_form.replace("ё", "е")]
        if surface.isupper() or not parses[0].is_known:
            forms.append(word)
        return tuple(dict.fromkeys(forms))
    if re.fullmatch(r"[+−-]?\d[\d \u00a0\u202f]*(?:[.,]\d+)?", word):
        return (re.sub(r"\s", "", word).replace("−","-").lstrip("+").replace(",", "."),)
    return (word,)


def exact_phrases(queries, extracted=()):
    """Quoted text and attested multiword names supplied by the existing expansion call."""
    candidates = [next(v for v in m.groups() if v) for q in queries for m in _QUOTED.finditer(q)]
    normalized = [" ".join(_surface(m.group()) for m in _TOKEN.finditer(q)) for q in queries]
    for value in extracted:
        key = " ".join(_surface(m.group()) for m in _TOKEN.finditer(value))
        if key and any(" " + key + " " in " " + q + " " for q in normalized):
            candidates.append(value)
    result = {}
    for value in candidates:
        parts = tuple(_surface(m.group()) for m in _TOKEN.finditer(value))
        if 1 < len(parts) <= 20:
            result.setdefault(parts, "«" + value.strip() + "»")
    return {label: parts for parts, label in result.items()}


def tokens(text):
    for match in _TOKEN.finditer(text):
        surface = match.group()
        forms = _forms(surface)
        if surface.casefold() in _STOP or forms[0] in _STOP:
            continue
        yield match.start(), match.end(), forms
        # Years often appear as a range in a question and as individual column
        # labels in a table. Preserve the range itself for exact code matches.
        if re.fullmatch(r"\d{4}[-‐‑‒–—]\d{4}", surface):
            yield match.start(), match.start()+4, (surface[:4],)
            yield match.end()-4, match.end(), (surface[-4:],)


def query_terms(queries):
    """One ordered set for a single BM25 run. Query and index use the same analyzer."""
    terms = {}
    for query in queries:
        for _, _, forms in tokens(query):
            label = forms[0]
            terms[label] = tuple(dict.fromkeys((*terms.get(label, ()), *forms)))
    return terms


def display_terms(queries):
    labels = {}
    for query in queries:
        for a,b,forms in tokens(query):
            surface = query[a:b]
            if surface.isupper() or len(forms)>1 or any(c.isdigit() for c in surface):
                labels.setdefault(forms[0], surface)
            elif surface.istitle():
                labels.setdefault(forms[0], forms[0].capitalize())
    return labels


def fts_token(term):
    # FTS5 must treat AB-17, AB/17 and AB17 as different single terms.
    return "x" + term.encode("utf-8").hex()


def index_text(body):
    return " ".join(fts_token(term) for _, _, forms in tokens(body) for term in forms)


def surface_text(body):
    return " ".join(fts_token(_surface(m.group())) for m in _TOKEN.finditer(body))


def term_matches(body, start, terms, phrases=None):
    by_form = {}
    for label, forms in terms.items():
        for form in forms:
            by_form.setdefault(form, []).append(label)
    matches = []
    for a, b, forms in tokens(body):
        labels = dict.fromkeys(label for form in forms for label in by_form.get(form, ()))
        matches.extend({"start": start + a, "stop": start + b, "term": label} for label in labels)
    if phrases:
        pieces = list(_TOKEN.finditer(body))
        surfaces = tuple(_surface(m.group()) for m in pieces)
        for label, parts in phrases.items():
            for i in range(len(pieces)-len(parts)+1):
                if surfaces[i:i+len(parts)] == parts:
                    matches.append({"start": start+pieces[i].start(), "stop": start+pieces[i+len(parts)-1].end(), "term": label})
    return matches
