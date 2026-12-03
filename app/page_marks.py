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


def tokens(s):
    text = unicodedata.normalize("NFKC", s).casefold().replace("ё", "е")
    return re.findall(r"\d+(?:[.,]\d+)?|[^\W\d_]+", text.replace(".", ","))


@lru_cache(maxsize=48)
def page_words(sid, doc, page):
    path, pdf = original(sid, doc, page)
    if pdf:
        with pdfplumber.open(path, pages=[page]) as file:
            p = file.pages[0]
            words = [(w["text"], w["x0"]/p.width, w["top"]/p.height, w["x1"]/p.width, w["bottom"]/p.height)
                     for w in p.extract_words() if w["text"].strip()]
            if words:
                return words
    data = render(sid, doc, page, "full")
    with Image.open(BytesIO(data)) as image:
        width, height = image.size
    output = subprocess.run(["tesseract", "stdin", "stdout", "-l", "rus+eng", "--psm", "3", "tsv"],
                            input=data, capture_output=True, timeout=60, check=True,
                            env={**os.environ, "OMP_THREAD_LIMIT": "1"}).stdout.decode()
    words = []
    for row in csv.DictReader(output.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] == "5" and row.get("text", "").strip():
            x, y, w, h = [int(row[k]) for k in ("left", "top", "width", "height")]
            words.append((row["text"], x/width, y/height, (x+w)/width, (y+h)/height))
    return words


def locate(sid, doc, page, anchors, fallback, region, exact_only=False):
    x0, y0, x1, y1 = BOX[region]
    words = [w for w in page_words(sid, doc, page) if x0 <= (w[1]+w[3])/2 <= x1 and y0 <= (w[2]+w[4])/2 <= y1]
    sequence = [(t, i) for i, w in enumerate(words) for t in tokens(w[0])]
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
    for a in anchors:
        needle = tokens(a)
        ids = match(needle)
        if not ids and exact_only:
            # PDFium extracts one column at a time, while pdfplumber may interleave
            # columns at a line break. Paint only lines which match uniquely on this page.
            for line in a.splitlines():
                part = tokens(line)
                if len(part) >= 2 and sum(map(len, part)) >= 10:
                    add(match(part))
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
