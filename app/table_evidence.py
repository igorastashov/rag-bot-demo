"""Read ruled PDF tables while preserving the headers of merged rows and columns."""
from io import BytesIO
import re

import numpy as np
from PIL import Image
from pdfplumber.table import Table, cells_to_tables, edges_to_intersections, intersections_to_cells
from pdfplumber.utils import extract_text
from scipy.ndimage import maximum_filter1d, minimum_filter1d


def _bands(indices, gap=1):
    return np.split(indices, np.flatnonzero(np.diff(indices) > gap) + 1) if len(indices) else []


def _lines(ink, axis):
    length = ink.shape[axis]
    span = max(14, length // 30)
    # Allow a small skew without bridging neighbouring rows or columns.
    expanded = maximum_filter1d(ink, 3, axis=1-axis)
    mask = maximum_filter1d(minimum_filter1d(expanded, span, axis=axis), span, axis=axis)
    scores = mask.sum(axis=axis)
    lines = []
    for band in _bands(np.flatnonzero(scores > length * .15), gap=3):
        pos = int(band[np.argmax(scores[band])])
        # At a confirmed ruling, keep short segments too. A merged header
        # may interrupt a vertical rule for just one line of text.
        strip = expanded[:,pos] if axis==0 else expanded[pos]
        for run in _bands(np.flatnonzero(strip), gap=2):
            if len(run) >= max(8, span//3):
                lines.append((pos, int(run[0]), int(run[-1])))
    return lines


def _raster_tables(page, image):
    ink = np.asarray(Image.open(BytesIO(image)).convert("L")) < 160
    h, w = ink.shape
    horizontal, vertical = _lines(ink, 1), _lines(ink, 0)
    if not (3 <= len(horizontal) <= 600 and 2 <= len(vertical) <= 180):
        return []
    # Open-sided printed tables often end horizontal rules at the same x.
    # Infer a side only from several aligned endpoints, within their y extent.
    for index in (1, 2):
        ends = sorted((s[index],s[0]) for s in horizontal)
        coords = np.array([x for x,_ in ends])
        for band in _bands(np.unique(coords), gap=3):
            ys = [y for x,y in ends if band[0] <= x <= band[-1]]
            x = int(np.median(band))
            if len(set(ys)) >= 4 and not any(abs(v[0]-x)<5 for v in vertical):
                vertical.append((x,min(ys),max(ys)))
    left, top, right, bottom = page.bbox
    sx, sy = (right-left)/w, (bottom-top)/h
    edges = [dict(orientation="h", x0=left+a*sx, x1=left+b*sx, top=top+y*sy, bottom=top+y*sy)
             for y,a,b in horizontal]
    edges.extend(dict(orientation="v", x0=left+x*sx, x1=left+x*sx, top=top+a*sy, bottom=top+b*sy)
                 for x,a,b in vertical)
    vertices = edges_to_intersections(edges, 4*sx, 4*sy)
    if len(vertices)>5000:
        return []
    return [Table(page,cells) for cells in cells_to_tables(intersections_to_cells(vertices))]


def _column_spans(chars, cell, xs, start, end, text):
    if end == start+1:
        return [(start,end,text)]
    x0,y0,x1,y1 = cell
    inside = [c for c in chars if c["text"].strip() and x0 <= (c["x0"]+c["x1"])/2 < x1
              and y0 <= (c["top"]+c["bottom"])/2 < y1]
    if not inside:
        return [(start,end,text)]
    # Some headers use a wide gutter instead of a printed divider. Only
    # separate groups when ink is present on both sides of a clear gutter.
    gap = np.median([c["height"] for c in inside])
    cuts = [start]
    for j in range(start+1,end):
        left = [c["x1"] for c in inside if c["x0"]<xs[j]]
        right = [c["x0"] for c in inside if c["x1"]>xs[j]]
        if left and right and min(right)-max(left)>gap and max(left)<=xs[j]<=min(right):
            cuts.append(j)
    if len(cuts)==1:
        return [(start,end,text)]
    cuts.append(end)
    return [(a,b," ".join(extract_text([c for c in inside if xs[a] <= (c["x0"]+c["x1"])/2 < xs[b]]).split()))
            for a,b in zip(cuts,cuts[1:])]


def table_text(page, image):
    if not page.chars or len(page.chars)>30000 or len(page.edges)>4000:
        return ""
    tables = page.find_tables()
    if not tables and page.images:
        tables = _raster_tables(page, image)
    output = []
    for table in tables[:5]:
        rows = table.rows
        if len(rows)<2 or len(rows)>200 or not 2 <= len(rows[0].cells) <= 32:
            continue
        xs = sorted({x for cell in table.cells for x in (cell[0],cell[2])})
        ys = sorted({y for cell in table.cells for y in (cell[1],cell[3])})
        if len(xs)>33 or len(ys)>201:
            continue
        grid = [[""]*(len(xs)-1) for _ in ys[:-1]]
        for row, values in zip(rows, table.extract()):
            for cell,value in zip(row.cells,values):
                if not cell or not value:
                    continue
                x0,y0,x1,y1 = cell
                value = " ".join(value.split())
                for a,b,text in _column_spans(page.chars, cell, xs, xs.index(x0), xs.index(x1), value):
                    for i in range(ys.index(y0),ys.index(y1)):
                        for j in range(a,b):
                            grid[i][j] = text
        filled_rows = {tuple(row) for row in grid if sum(bool(v) for v in row)>=2}
        if len(filled_rows)<2:
            continue
        # A row-spanning label beside a column-spanning label establishes
        # the depth of a stacked header. Missing data never implies a header.
        first_cells = [cell for cell in rows[0].cells if cell]
        depth = max((ys.index(cell[3]) for cell in first_cells), default=1)
        if (1 < depth <= 5 and depth < len(grid)
                and any(xs.index(cell[2]) - xs.index(cell[0]) > 1 for cell in first_cells)
                and all(any(re.search(r"[^\W\d_]", v) for v in row) for row in grid[:depth])):
            headings = [" · ".join(dict.fromkeys(v for v in column if v)) for column in zip(*grid[:depth])]
            grid = [headings, *grid[depth:]]
        grid = [row for row in grid if any(row)]
        output.append("\n".join(" | ".join(row) for row in grid))
    return "\n\n".join(output)
