"""Map saved character ranges to unambiguous words on the physical page."""
from collections import defaultdict
from bisect import bisect_left, bisect_right
import re
import unicodedata

from . import passages
from .page_marks import page_words, _continuous


def _units(items, adjacent):
    """Preserve whole codes and bind a separate sign to its number before alignment."""
    out = []
    for raw, a, b in items:
        value = unicodedata.normalize("NFC",raw)
        if out and value[:1].isdigit() and out[-1][0] in {"+","-","−","–","±"} and adjacent(out[-1][2],a):
            sign,start,_ = out.pop()
            out.append((sign+value,start,b))
        else:
            out.append((value,a,b))
    return out


def _unique_windows(sequence, size):
    starts = {}
    for i in range(len(sequence) - size + 1):
        window = tuple(sequence[i:i + size])
        starts[window] = None if window in starts else i
    return starts


def _align(logical, physical):
    """Use context to disambiguate repeated words, including overlaps between adjacent windows."""
    possible = defaultdict(set)
    reverse = defaultdict(set)
    for size in (7, 4, 2, 1):
        left, right = _unique_windows(logical, size), _unique_windows(physical, size)
        for window, i in left.items():
            j = right.get(window)
            if i is None or j is None:
                continue
            for a, b in zip(range(i,i+size),range(j,j+size)):
                possible[a].add(b)
                reverse[b].add(a)
    return {i:j for i, js in possible.items() if len(js) == 1
            for j in js if len(reverse[j]) == 1}


def page_index(sid, doc, page, chunk_index=None, channels=(), matches=(), spans=(), search=False):
    data = passages.read_document(sid, doc)
    rows = [r for r in data["chunks"] if r["page"] == page]
    selected = [r for r in rows if not search or r["seq"] == chunk_index
                or (r["start"],r["stop"]) in spans or any(r["start"] <= a < b <= r["stop"] for a,b in matches)]
    valid = [r for r in rows if 0 <= r["start"] < r["stop"] <= len(data["text"])]
    owners = valid if search else [r for r in selected if r in valid]
    semantic = list(spans) if spans else [(r["start"],r["stop"]) for r in valid if r["seq"] == chunk_index]
    result = {"marks":[], "mapped":0, "total":0, "chunks":[r["seq"] for r in selected],
              "unplaced":sum(r not in valid for r in selected)}
    if not owners:
        return result
    lo, hi = min(r["start"] for r in valid), max(r["stop"] for r in valid)
    text = data["text"]
    logical = _units(((m.group(),m.start(),m.end()) for m in re.compile(r"\S+").finditer(text,lo,hi)),
                     lambda end,start: "\n" not in text[end:start])
    words = page_words(sid, doc, page)
    physical = _units(((w[0],i,i+1) for i,w in enumerate(words)),
                      lambda end,start: abs(words[end-1][2]-words[start][2]) <= .5*(words[start][4]-words[start][2])
                      and _continuous([end-1,start],words))
    align = _align([t for t,_,_ in logical], [t for t,_,_ in physical])
    starts, stops = [a for _,a,_ in logical], [b for _,_,b in logical]
    lexical = set()
    for a,b in matches:
        ids = range(bisect_right(stops,a),bisect_left(starts,b))
        if ids and all(i in align for i in ids):
            boxes = [w for i in ids for w in range(*physical[align[i]][1:])]
            if _continuous(boxes,words):
                lexical.update(ids)
    intervals = sorted(matches)
    hit = 0
    by_word = defaultdict(set)
    for i, (_, start, stop) in enumerate(logical):
        included = tuple(r["seq"] for r in owners if r["start"] < stop and r["stop"] > start)
        if not included:
            continue
        while hit < len(intervals) and intervals[hit][1] <= start:
            hit += 1
        term = "bm25" in channels and hit < len(intervals) and intervals[hit][0] < stop
        vector = "vector" in channels and any(a < stop and b > start for a,b in semantic)
        layer = "index" if not search else "bm25" if term else "vector" if vector else None
        if layer:
            result["total"] += 1
            if i in align and (not term or i in lexical):
                result["mapped"] += 1
                for word in range(*physical[align[i]][1:]):
                    by_word[word].add((included,layer))
    groups = defaultdict(list)
    for word, tags in by_word.items():
        # A box is one whole rendered word. Prefer its actual lexical match to the semantic background.
        seqs = tuple(sorted({n for included,_ in tags for n in included}))
        layers = {layer for _,layer in tags}
        layer = "bm25" if "bm25" in layers else next(iter(layers))
        groups[seqs,layer].append([round(v,5) for v in words[word][1:]])
    result["marks"] = [{"chunks":seqs,"layer":layer,"boxes":boxes} for (seqs,layer),boxes in groups.items()]
    return result
