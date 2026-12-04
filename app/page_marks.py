"""Locate exact phrases in native PDF words or OCR word boxes on a page image."""
from functools import lru_cache
from io import BytesIO
import csv
import os
import re
import subprocess
import unicodedata

import pdfplumber
from PIL import Image

from .page_evidence import original, render, BOX
from .document_text import scan_with_caption


def tokens(s):
    text = unicodedata.normalize("NFKC", s).casefold().replace("ё", "е")
    return re.findall(r"\d+(?:[.,]\d+)?|[^\W\d_]+", text.replace(".", ","))


def literal_tokens(text):
    # Preserve signs, decimal marks, mathematical symbols and code separators.
    return re.findall(r"\w+|[^\w\s]", unicodedata.normalize("NFC", text))


def _continuous(ids, words):
    for first, second in zip(ids,ids[1:]):
        if first >= second:
            return False
        a,b = words[first],words[second]
        height = max(a[4]-a[2], b[4]-b[2])
        unit = max((a[3]-a[1])/max(1,len(a[0])), (b[3]-b[1])/max(1,len(b[0])))
        ascent = b[2] - a[2]
        if abs(ascent) <= .5*height:
            if second != first+1 or b[1] < a[1]-.3*unit or b[1]-a[3] > max(4*unit, 1.6*height):
                return False
        elif not 0 < ascent <= 2.3*height:
            return False
    return bool(ids)


def _join_lines(lines, words):
    if not lines or not all(lines):
        return []
    ids = [i for line in lines for i in line]
    if not _continuous(ids,words):
        return []
    left, right = min(words[i][1] for i in ids), max(words[i][3] for i in ids)
    skipped = (words[k] for x,y in zip(lines,lines[1:]) for k in range(x[-1]+1,y[0]))
    return [] if any(left <= (w[1]+w[3])/2 <= right for w in skipped) else ids


@lru_cache(maxsize=48)
def page_words(sid, doc, page):
    path, pdf = original(sid, doc, page)
    native = []
    if pdf:
        with pdfplumber.open(path, pages=[page]) as file:
            p = file.pages[0]
            words = [(w["text"], w["x0"]/p.width, w["top"]/p.height, w["x1"]/p.width, w["bottom"]/p.height)
                     for w in p.extract_words() if w["text"].strip()]
            if words:
                if not scan_with_caption(" ".join(w[0] for w in words), p.width, p.height,
                                         ((im["x0"], im["y0"], im["x1"], im["y1"]) for im in p.images)):
                    return words
                native = words
    data = render(sid, doc, page, "full")
    with Image.open(BytesIO(data)) as image:
        width, height = image.size
    output = subprocess.run(["tesseract", "stdin", "stdout", "-l", "rus+eng", "--psm", "3", "tsv"],
                            input=data, capture_output=True, timeout=60, check=True,
                            env={**os.environ, "OMP_THREAD_LIMIT": "1"}).stdout.decode()
    words = native.copy()
    for row in csv.DictReader(output.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] == "5" and row.get("text", "").strip():
            x, y, w, h = [int(row[k]) for k in ("left", "top", "width", "height")]
            cx, cy = (x+w/2)/width, (y+h/2)/height
            if not any(left <= cx <= right and top <= cy <= bottom for _, left, top, right, bottom in native):
                words.append((row["text"], x/width, y/height, (x+w)/width, (y+h)/height))
    return words


def locate(sid, doc, page, anchors, fallback, region, exact_only=False, graph_excerpt=False, quote_spans=()):
    x0, y0, x1, y1 = BOX[region]
    words = [w for w in page_words(sid, doc, page) if x0 <= (w[1]+w[3])/2 <= x1 and y0 <= (w[2]+w[4])/2 <= y1]
    tokenize = literal_tokens if exact_only else tokens
    sequence = [(t, i) for i, w in enumerate(words) for t in tokenize(w[0])]
    positions = {}
    for i, (t, _) in enumerate(sequence):
        positions.setdefault(t, []).append(i)
    stream = [t for t, _ in sequence]
    def match(needle):
        size = len(needle)
        if not size:
            return []
        starts = [i for i in positions.get(needle[0], ()) if stream[i:i+size] == needle]
        if len(starts) != 1:
            return []
        i = starts[0]
        if exact_only and needle[0][0].isdigit() and i and stream[i-1] in {"+","-","−","–","±"}:
            # An unsigned value must not be presented as an exact citation of its signed counterpart.
            return []
        return list(dict.fromkeys(k for _, k in sequence[i:i+size]))
    groups, seen = [], set()
    def add(ids):
        fresh = [i for i in ids if i not in seen]
        if not fresh:
            return
        seen.update(fresh)
        boxes = [words[i] for i in fresh]
        groups.append({"text": " ".join(w[0] for w in boxes),
                       "boxes": [[round(v, 5) for v in w[1:]] for w in boxes]})
    mode = "quotes"
    aligned = None
    for a in anchors:
        needle = tokenize(a)
        ids = match(needle)
        if exact_only and not _continuous(ids, words):
            ids = []
            # In a multi-column PDF the other column can interrupt two consecutive
            # lines. Require every line in the citation and verify its physical continuity.
            lines = [match(literal_tokens(line)) for line in a.splitlines() if line.strip()]
            if len(lines)>1:
                ids = _join_lines(lines,words)
                if not ids and graph_excerpt:
                    # Only the server-verified graph span may display a labelled partial quote.
                    run = []
                    for line in lines:
                        candidate = _join_lines([*run,line],words)
                        if candidate:
                            run.append(line)
                        else:
                            run = [line] if _continuous(line,words) else []
                            candidate = line if run else []
                        if len(candidate) > len(ids):
                            ids = candidate
                    if ids:
                        mode = "graph_excerpt"
        if not ids and exact_only and quote_spans and region == "full":
            from .index_marks import quote_locations
            if aligned is None:
                aligned = quote_locations(sid, doc, page, anchors, quote_spans, words)
            runs, partial = aligned.get(a, ([], False))
            for run in runs:
                add(run)
            if partial:
                mode = "quote_excerpt"
        if not ids and not exact_only:
            # A merged cell can span several rows. Locate the exact adjacent
            # cells that are present on a row, without painting the intervening rows.
            numeric = [t for t in needle if t[0].isdigit()]
            for size in range(min(8, len(numeric)), 1, -1):
                for start in range(len(numeric) - size + 1):
                    ids = match(numeric[start:start+size])
                    if ids:
                        break
                if ids:
                    mode = "cells"
                    break
        add(ids)
    if not groups and fallback and not exact_only:
        mode = "matches"
        # Exact contiguous phrases in historical answers, longest first. Require
        # unique positions; short numeric matches must contain a decimal separator.
        seq = tokens(fallback)
        for length in (7, 5, 3, 1):
            for i, token in enumerate(seq[:1400]):
                if i + length > len(seq) or (length == 1 and not re.fullmatch(r"\d+,\d+", token)):
                    continue
                add(match(seq[i:i+length]))
                if len(groups) >= 8:
                    break
            if len(groups) >= 8:
                break
    return {"marks": groups, "mode": mode}
