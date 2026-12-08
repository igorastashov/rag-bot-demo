"""Locate exact phrases in native PDF words or OCR word boxes on a page image."""
from functools import lru_cache
from contextlib import closing
from io import BytesIO
import ctypes
import csv
import math
import os
import re
import subprocess
import unicodedata

import pypdfium2 as pdfium
import pdfplumber
from PIL import Image

from .citations import _literal
from .page_evidence import original, render, BOX
from .document_text import _pdfium_lock, scan_with_caption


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


def _native_words(path, number):
    """Use the same glyph sequence as ingestion, including repeated numbers in charts."""
    with _pdfium_lock, pdfium.PdfDocument(path) as file, closing(file[number-1]) as page, closing(page.get_textpage()) as layer:
        width, height = page.get_size()
        # Use the same display transform as page.render(), including CropBox and /Rotate.
        w, h = max(1, round(width * 32)), max(1, round(height * 32))
        def display(x, y):
            dx, dy = ctypes.c_int(), ctypes.c_int()
            if not pdfium.raw.FPDF_PageToDevice(page, 0, 0, w, h, 0, x, y, dx, dy):
                raise ValueError("Не удалось преобразовать координаты страницы.")
            return dx.value / w, dy.value / h

        words = []
        token = []
        boxes = []
        def finish():
            if token and boxes:
                # PDFium reports glyphs in page space with the origin at the bottom.
                a = display(min(v[0] for v in boxes), min(v[1] for v in boxes))
                b = display(max(v[2] for v in boxes), max(v[3] for v in boxes))
                left, top = max(0, min(a[0], b[0])), max(0, min(a[1], b[1]))
                right, bottom = min(1, max(a[0], b[0])), min(1, max(a[1], b[1]))
                if left < right and top < bottom:
                    words.append(("".join(token), left, top, right, bottom))
            token.clear()
            boxes.clear()
        for i in range(layer.count_chars()):
            code = pdfium.raw.FPDFText_GetUnicode(layer, i)
            if not code or code > 0x10ffff:
                continue
            char = chr(code)
            if char.isspace() or unicodedata.category(char) == "Cc":
                finish()
                continue
            # The ink box of some embedded/scanned fonts is a horizontal line.
            # The typographic box still has the position and height of the glyph.
            box = layer.get_charbox(i, loose=True)
            if all(map(math.isfinite, box)) and box[0] < box[2] and box[1] < box[3]:
                if boxes:
                    prior = boxes[-1]
                    gap = max(box[0]-prior[2], prior[0]-box[2], box[1]-prior[3], prior[1]-box[3])
                    size = max(box[2]-box[0], box[3]-box[1], prior[2]-prior[0], prior[3]-prior[1])
                    if gap > 2 * size:
                        finish()
                boxes.append(box)
            token.append(char)
        finish()
        images = (obj.get_bounds() for obj in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]))
        needs_ocr = not words or scan_with_caption(" ".join(w[0] for w in words), width, height, images)
        return words, needs_ocr


@lru_cache(maxsize=48)
def page_words(sid, doc, page):
    path, pdf = original(sid, doc, page)
    native = []
    if pdf:
        native, needs_ocr = _native_words(path, page)
        if not needs_ocr:
            return native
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


@lru_cache(maxsize=32)
def _printed_tables(sid, doc, number):
    from .column_comparison import _viewport
    path, is_pdf = original(sid, doc, number)
    if not is_pdf:
        return []
    with pdfplumber.open(path,pages=[number]) as file:
        page = file.pages[0]
        left,top,right,bottom = _viewport(page)
        width,height = right-left,bottom-top
        area = page.within_bbox((left,top,right,bottom),strict=False)
        if len(area.edges) > 4000 or len(area.chars) > 30000:
            return []
        tables = []
        for table in area.find_tables()[:5]:
            if len(table.rows)>200 or len(table.columns)>32:
                continue
            rows = []
            for row, values in zip(table.rows,table.extract()):
                cells = []
                for box,value in zip(row.cells,values):
                    if box and value:
                        x0,y0,x1,y1 = box
                        cells.append((literal_tokens(value),((x0-left)/width,(y0-top)/height,(x1-left)/width,(y1-top)/height)))
                rows.append(cells)
            tables.append(rows)
        return tables


def _quoted_cells(anchor, tables, words):
    # Require the full row(s) in one unique grid. Preserve units, signs and missing-value symbols.
    lines = [line.strip() for line in anchor.splitlines() if line.strip()]
    expected = [[literal_tokens(cell) for cell in line.split(" | ") if cell.strip()] for line in lines]
    matches = []
    for rows in tables:
        for i in range(len(rows)-len(lines)+1):
            block = rows[i:i+len(lines)]
            for parts,row in zip(expected,block):
                actual = [tokens for tokens,_ in row]
                if len(actual)<2 or not parts:
                    break
                expected_cells = actual if len(parts)>1 else [[t for cell in actual for t in cell]]
                if parts!=expected_cells:
                    break
            else:
                matches.append(block)
    if len(matches)!=1:
        return []
    marked = []
    for row in matches[0]:
        for tokens,(x0,y0,x1,y1) in row:
            ids = [i for i,w in enumerate(words) if x0<=(w[1]+w[3])/2<x1 and y0<=(w[2]+w[4])/2<y1]
            if [t for i in ids for t in literal_tokens(words[i][0])]!=tokens:
                return []
            marked.append(ids)
    return marked


def _layout_marks(sid, doc, page, anchors, region):
    """Map an exact layout quote to its printed words without flattening table columns."""
    from .column_comparison import _viewport

    path, is_pdf = original(sid, doc, page)
    if not is_pdf:
        return []
    marks = []
    with pdfplumber.open(path, pages=[page]) as file:
        sheet = file.pages[0]
        if len(sheet.chars) > 30000:
            return []
        textmap = sheet.get_textmap(layout=True)
        left, top, right, bottom = _viewport(sheet)
        width, height = right-left, bottom-top
        x0, y0, x1, y1 = BOX[region]
        for anchor in anchors:
            try:
                match = _literal(anchor, textmap.as_string)
            except ValueError:
                continue
            if not match:
                continue
            boxes = []
            for word in re.finditer(r"\S+", match.group()):
                glyphs = [glyph for _, glyph in textmap.tuples[match.start()+word.start():match.start()+word.end()] if glyph]
                if not glyphs:
                    continue
                box = [(min(g["x0"] for g in glyphs)-left)/width,
                       (min(g["top"] for g in glyphs)-top)/height,
                       (max(g["x1"] for g in glyphs)-left)/width,
                       (max(g["bottom"] for g in glyphs)-top)/height]
                if not (x0 <= box[0] < box[2] <= x1 and y0 <= box[1] < box[3] <= y1):
                    boxes = []
                    break
                boxes.append([round(v, 5) for v in box])
            if boxes:
                marks.append({"text": " ".join(match.group().split()), "boxes": boxes})
    return marks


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
        if exact_only:
            end = i+size
            # A token sequence can occur inside a longer signed number, decimal or
            # identifier. Its enclosing glyph box would falsely highlight that value.
            if needle[0][0].isalnum() and i:
                if needle[0][0].isdigit() and stream[i-1] in {"+","-","−","–","±"}:
                    return []
                same = sequence[i-1][1] == sequence[i][1]
                if same and (stream[i-1] in {"/","-"} or
                             stream[i-1] in {".",","} and i >= 2 and stream[i-2][-1].isdigit()):
                    return []
            if needle[-1][-1].isalnum() and end < len(stream) and sequence[end-1][1] == sequence[end][1]:
                if stream[end] in {"/","-"} or (stream[end] in {".",","} and end+1 < len(stream)
                        and sequence[end][1] == sequence[end+1][1] and stream[end+1][0].isdigit()):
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
    unmarked_layout = []
    for a in anchors:
        needle = tokenize(a)
        ids = match(needle)
        if exact_only and not _continuous(ids, words):
            ids = []
            if not graph_excerpt and len(needle)>=2:
                try:
                    cells = _quoted_cells(a,_printed_tables(sid,doc,page),words)
                except (FileNotFoundError,IndexError):
                    cells = []
                if cells:
                    for cell in cells:
                        add(cell)
                    continue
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
        found_original = False
        if not ids and exact_only and quote_spans and region == "full":
            from .index_marks import quote_locations
            if aligned is None:
                aligned = quote_locations(sid, doc, page, anchors, quote_spans, words)
            runs, partial = aligned.get(a, ([], False))
            for run in runs:
                add(run)
            found_original = bool(runs)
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
        if exact_only and not graph_excerpt and not ids and not found_original and "\n" in a.strip():
            unmarked_layout.append(a)
    if unmarked_layout:
        try:
            groups.extend(_layout_marks(sid, doc, page, unmarked_layout, region))
        except (FileNotFoundError, IndexError):
            pass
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
