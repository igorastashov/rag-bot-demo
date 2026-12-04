"""Ground the row label, column header path and value in the native PDF."""
import math
import re
import unicodedata
from collections import Counter
from statistics import median


def compact(value):
    return "".join(unicodedata.normalize("NFKC", value).split())


def build_rows(table, page_size, native_words):
    width, height = page_size
    data = table.data
    if not (3 <= data.num_cols <= 64 and 2 <= data.num_rows <= 500):
        return []
    cells = data.table_cells
    headers = [c for c in cells if c.column_header]
    if not headers:
        return []
    depth = max(c.end_row_offset_idx for c in headers)
    if depth > 6:
        return []
    first_headings = {compact(c.text).casefold() for c in headers if c.start_col_offset_idx == 0 and c.text.strip()}
    if any(c.start_col_offset_idx > 0 and compact(c.text).casefold() in first_headings for c in headers):
        # Two independent tables sometimes appear side by side as a single predicted grid.
        return []
    xc = [[] for _ in range(data.num_cols)]
    yc = [[] for _ in range(data.num_rows)]
    for cell in cells:
        if not cell.bbox or not cell.text.strip():
            continue
        b = cell.bbox.to_top_left_origin(page_height=height)
        if not cell.column_header and cell.end_col_offset_idx == cell.start_col_offset_idx+1:
            xc[cell.start_col_offset_idx].append((b.l+b.r)/2)
        if cell.end_row_offset_idx == cell.start_row_offset_idx+1:
            yc[cell.start_row_offset_idx].append((b.t+b.b)/2)
    centers_x = [median(v) if v else None for v in xc]
    centers_y = [median(v) if v else None for v in yc]

    def within(center, centers, first, last):
        middle = [v for v in centers[first:last] if v is not None]
        if not middle:
            return False
        before = next((v for v in reversed(centers[:first]) if v is not None), None)
        after = next((v for v in centers[last:] if v is not None), None)
        return ((before is None or center > (before+middle[0])/2)
                and (after is None or center < (middle[-1]+after)/2))
    cache = {}

    def ground(cell):
        key = id(cell)
        if key in cache:
            return cache[key]
        cache[key] = None
        if not cell.bbox or not cell.text.strip() or len(cell.text) > 400:
            return None
        box = cell.bbox.to_top_left_origin(page_height=height)
        x, y, r, b = box.l, box.t, box.r, box.b
        if not all(map(math.isfinite, (x, y, r, b))) or not (0 <= x < r <= width+1 and 0 <= y < b <= height+1):
            return None
        if not (within((y+b)/2,centers_y,cell.start_row_offset_idx,cell.end_row_offset_idx)
                and within((x+r)/2,centers_x,cell.start_col_offset_idx,cell.end_col_offset_idx)):
            return None
        inside = [w for w in native_words if x-.6 <= (w[1]+w[3])/2 <= r+.6 and y-.6 <= (w[2]+w[4])/2 <= b+.6]
        if compact(" ".join(w[0] for w in inside)) != compact(cell.text):
            return None
        result = {"text": " ".join(cell.text.split()), "box": [round(max(0,min(1,v)),6)
                  for v in (x/width, y/height, r/width, b/height)]}
        cache[key] = result
        return result

    paths = {}
    for col in range(1, data.num_cols):
        path = sorted((c for c in headers if c.start_col_offset_idx <= col < c.end_col_offset_idx),
                      key=lambda c: c.start_row_offset_idx)
        # A missing leaf (e.g. one year under a grouped measure) cannot be inferred.
        if not path or path[-1].end_col_offset_idx-path[-1].start_col_offset_idx != 1:
            continue
        if path[-1].end_row_offset_idx != depth or any(p.end_row_offset_idx != q.start_row_offset_idx
                                                       for p,q in zip(path,path[1:])):
            continue
        verified = [ground(c) for c in path]
        if all(verified):
            paths[col] = verified
    names = {col: tuple(c["text"] for c in path) for col,path in paths.items()}
    counts = Counter(names.values())
    grid = data.grid
    rows = []
    for row in grid[depth:]:
        label = ground(row[0])
        if not label or not re.search(r"[^\W\d_]", label["text"]) or row[0].end_col_offset_idx != 1:
            continue
        labels = [label]
        first_value = 1
        for key_cell in row[1:]:
            if not key_cell.row_header and not re.match(r"^\s*[^\W\d_]", key_cell.text):
                break
            key_label = ground(key_cell)
            if not key_label or key_cell.end_col_offset_idx-key_cell.start_col_offset_idx != 1:
                labels = []
                break
            labels.append(key_label)
            first_value += 1
        if not labels:
            continue
        texts, lines = [], []
        pos = 0
        for col, path in paths.items():
            cell = row[col]
            if col < first_value or cell.end_col_offset_idx-cell.start_col_offset_idx != 1 or counts[names[col]] != 1:
                continue
            value = ground(cell)
            if not value or not any(c.isdigit() for c in value["text"]):
                continue
            parts = [*labels, *path, value]
            line = " | ".join(c["text"] for c in parts)
            # Keep each searchable fragment bounded, and keep every cell on its line.
            if texts and pos+len(line) > 1800:
                rows.append({"text": "\n".join(texts), "lines": lines})
                texts, lines, pos = [], [], 0
            lines.append({"start": pos, "stop": pos+len(line), "cells": parts})
            texts.append(line)
            pos += len(line)+1
        if texts:
            rows.append({"text": "\n".join(texts), "lines": lines})
    return rows
