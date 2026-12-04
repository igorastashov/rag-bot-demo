"""Compare two printed columns and retain the page coordinates of every operand."""
import re
from bisect import bisect_left
from decimal import Decimal

import pdfplumber

from .agent_tools import numeric, _source_grouping
from .page_evidence import original


def _text(words):
    return " ".join(w["text"] for w in words)


def _value(text, grouping):
    try:
        return numeric(text, grouping=grouping)
    except ValueError:
        return None


def _center(w):
    return (w["x0"] + w["x1"]) / 2


def _lines(words):
    lines = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if not lines or w["top"] - lines[-1][0]["top"] > .35 * (w["bottom"] - w["top"]):
            lines.append([])
        lines[-1].append(w)
    return [sorted(line, key=lambda w: w["x0"]) for line in lines]


def _cells(line, targets=()):
    cells = []
    protected = set()
    for words in (target.split() for target in targets):
        for i in range(len(line)-len(words)+1):
            part = line[i:i+len(words)]
            if [w["text"].casefold() for w in part] == words and all(
                    b["x0"]-a["x1"] < a["bottom"]-a["top"] for a,b in zip(part,part[1:])):
                protected.update([i,i+len(words)])
    for i,w in enumerate(line):
        if (not cells or i in protected or w["x0"] - cells[-1][-1]["x1"] > 1.4 * (w["bottom"] - w["top"])
                or w["text"].isdecimal() and cells[-1][-1]["text"].isdecimal()):
            cells.append([])
        cells[-1].append(w)
    return cells


def _headers(line, first, second, width):
    cells = _cells(line,(first,second))
    names = [_text(g).casefold() for g in cells]
    if first not in names or second not in names or len(cells) < 3:
        return []
    # A spread can contain two independently headed tables on the same baseline.
    starts = {i for i, name in enumerate(names) if name == names[0]}
    if first.isdecimal() and second.isdecimal():
        # A new set of descriptor headings after a run of numbered columns starts
        # a different panel even if its row-label heading differs from the first.
        starts.update(i for i in range(1,len(names)) if names[i-1].isdecimal() and not names[i].isdecimal())
    starts = sorted(starts)
    panels = []
    for start, stop in zip(starts, [*starts[1:], len(cells)]):
        labels = names[start:stop]
        if labels.count(first) != 1 or labels.count(second) != 1 or labels[0] in (first, second):
            continue
        heads = cells[start:stop]
        centers = [(cell[0]["x0"] + cell[-1]["x1"])/2 for cell in heads]
        def band(label):
            i = labels.index(label)
            gap = min(abs(centers[i] - x) for j,x in enumerate(centers) if j != i)
            return centers[i] - gap/2, centers[i] + gap/2
        right = cells[stop][0]["x0"] - 4 if stop < len(cells) else width
        left = heads[0][0]["x0"] - 4 if start else 0
        numeric_heads = [band(name)[0] for name in labels if re.fullmatch(r"\d{4}",name) and labels.count(name)==1]
        label_limit = min([band(first)[0],band(second)[0],*numeric_heads])
        between = heads[min(labels.index(first),labels.index(second))+1:max(labels.index(first),labels.index(second))]
        panels.append((left, right, label_limit, band(first), band(second), heads[labels.index(first)], heads[labels.index(second)], between))
    return panels


def _mark(words, width, height):
    return {"text": _text(words), "boxes": [[w["x0"]/width, w["top"]/height, w["x1"]/width, w["bottom"]/height] for w in words]}


def _viewport(page):
    # pdfplumber swaps CropBox axes on rotation, but its character coordinates
    # also reflect the axes. Bring the crop rectangle into that displayed space.
    x0,y0,x1,y1 = page.mediabox
    left,top,right,bottom = page.cropbox
    if page.rotation in (180,270):
        left,right = x0+x1-right,x0+x1-left
    if page.rotation in (90,180):
        top,bottom = y0+y1-bottom,y0+y1-top
    return max(x0,left),max(y0,top),min(x1,right),min(y1,bottom)


def _compare_rows(page, words, viewport, first, second):
    """Transpose a single ruled table whose first column identifies both operands."""
    left,top,right,bottom = viewport
    width,height = right-left,bottom-top
    by_height = sorted(words, key=lambda w:(w["top"]+w["bottom"])/2)
    centers = [top+(w["top"]+w["bottom"])/2 for w in by_height]

    def contents(cell):
        x0,y0,x1,y1 = cell
        inside = [w for w in by_height[bisect_left(centers,y0):bisect_left(centers,y1)] if x0 <= left+_center(w) < x1]
        if any(left+w["x0"] < x0-1 or left+w["x1"] > x1+1 or
               top+w["top"] < y0-1 or top+w["bottom"] > y1+1 for w in inside):
            raise ValueError("Текст пересекает границу ячейки.")
        return [w for line in _lines(inside) for w in line]

    candidates = []
    for table in page.find_tables():
        grid = [row.cells for row in table.rows]
        if not 3 <= len(grid) <= 200 or not 2 <= len(grid[0]) <= 32 or not all(grid[0]):
            continue
        heads = grid[0]
        # A section header spanning columns can change the interpretation.
        if any(len(row)!=len(heads) or any(not cell or abs(cell[0]-h[0])>1 or abs(cell[2]-h[2])>1
               for cell,h in zip(row,heads)) for row in grid[1:]):
            continue
        try:
            headings = [contents(cell) for cell in heads]
            names = [_text(col).casefold() for col in headings]
            labels = [contents(row[0]) for row in grid[1:]]
            keys = [_text(group).casefold() for group in labels]
            if not all(names) or len(set(names)) != len(names) or keys.count(first)!=1 or keys.count(second)!=1:
                continue
            i,j = keys.index(first),keys.index(second)
            # A second all-text heading embedded in this grid could rename the
            # measurements above either operand. Leave such tables to page reading.
            if any(k not in (i,j) and all(any(c.isalpha() for c in value) and not any(c.isdigit() for c in value)
                   for value in map(lambda cell:_text(contents(cell)),grid[k+1][1:]))
                   for k in range(max(i,j))):
                continue
            markers = [_mark(labels[n],width,height) for n in (i,j)]
            rows = []
            for col in range(1,len(heads)):
                values = [contents(grid[n+1][col]) for n in (i,j)]
                rows.append({"label":_text(headings[col]), "printed":[_text(v) for v in values],
                             "marks":[*markers, _mark(headings[col],width,height),
                                      *[_mark(v,width,height) for v in values if v]]})
            candidates.append(([_text(labels[i])+" | "+_text(labels[j]), *rows], rows))
        except ValueError:
            continue
    if len(candidates) != 1:
        raise ValueError("Названия отсутствуют или встречаются в нескольких таблицах.")
    return candidates[0]


def _ambiguous_cell(line, group, band):
    low,high = band
    if any(w["x0"]+1 < border < w["x1"]-1 for border in band for w in line):
        return True
    if any(b["x0"]-a["x1"] > .6*(a["bottom"]-a["top"]) for a,b in zip(group,group[1:])):
        return True
    for a,b in zip(line,line[1:]):
        if not (a["text"].isdecimal() and re.fullmatch(r"\d{3}",b["text"])):
            continue
        if b["x0"]-a["x1"] <= .55*(a["bottom"]-a["top"]) and (
                (low <= _center(a) < high) != (low <= _center(b) < high)):
            return True
    return False


def extract(page, first, second):
    a,b = first.strip().casefold(), second.strip().casefold()
    if not a or not b or a == b:
        raise ValueError("Укажите два разных напечатанных заголовка.")
    viewport = _viewport(page)
    left,top,right,bottom = viewport
    cropped = page.within_bbox(viewport,strict=False)
    words = [{**w,"x0":w["x0"]-left, "x1":w["x1"]-left, "top":w["top"]-top, "bottom":w["bottom"]-top}
             for w in cropped.extract_words(x_tolerance=1)]
    width,height = right-left,bottom-top
    if len(words) > 16000:
        raise ValueError("На странице слишком много элементов для сравнения.")
    lines = _lines(words)
    headers = [(i, found) for i,line in enumerate(lines) if (found := _headers(line,a,b,width))]
    ordered, rows = [], []
    for h,(i,panels) in enumerate(headers):
        stop = headers[h+1][0] if h+1 < len(headers) else len(lines)
        for left,right,label_limit,first_band,second_band,col_a,col_b,between in panels:
            ordered.append(f"{_text(col_a)} | {_text(col_b)}")
            panel = [w for line in lines[i+1:stop] for w in line if left <= _center(w) < right]
            head_marks = [_mark(col,width,height) for col in (col_a,col_b)]
            preceding = None
            for line in _lines(panel):
                values = [[w for w in line if low <= _center(w) < high] for low,high in (first_band,second_band)]
                printed = [_text(v) for v in values]
                if any(values) and all(not re.search(r"\d",s) for s in printed) and any(
                        c.isalpha() for s in printed for c in s):
                    ordered.append(_text(line)[:300])
                    preceding = None
                    continue
                # Do not stitch separate values into a thousands group or use
                # an operand straddling a column boundary. Another row label
                # between the operands can belong to a neighbouring table.
                if any(_ambiguous_cell(line,group,band) for group,band in zip(values,(first_band,second_band))):
                    preceding = None
                    continue
                if any(any(c.isalpha() for c in w["text"]) and any(
                       head[0]["x0"]-2 <= _center(w) <= head[-1]["x1"]+2 for head in between) for w in line):
                    preceding = None
                    continue
                labels = [w for w in line if _center(w) < label_limit]
                if not any(w["text"].strip() for w in labels):
                    preceding = None
                    continue
                label = _text(labels)
                if not any(values):
                    if preceding and len(labels)==len(line) and line[0]["top"]-preceding["top"] <= 1.55*(line[0]["bottom"]-line[0]["top"]):
                        preceding["label"] += " " + label
                        preceding["marks"].append(_mark(labels,width,height))
                    elif any(c.isalpha() for c in label):
                        ordered.append(label[:260])
                    preceding = None
                    continue
                item = {"label":label,"printed":printed,"top":line[0]["top"],
                        "marks":[*head_marks,_mark(labels,width,height), *[_mark(v,width,height) for v in values if v]]}
                rows.append(item)
                ordered.append(item)
                preceding = item
    if not rows:
        if len(cropped.edges) > 4000:
            raise ValueError("Слишком много линий для однозначного сравнения строк.")
        ordered,rows = _compare_rows(cropped,words,viewport,a,b)
    if len(rows) > 180:
        raise ValueError("Не удалось однозначно выделить строки этих столбцов. Уточните заголовки или прочитайте оригинал.")
    grouping = _source_grouping([s for r in rows for s in r["printed"] if s])
    evidence = {}
    for i,r in enumerate(rows,1):
        left,right = r["printed"]
        quote = " | ".join([r["label"],left,right])
        values = [_value(v,grouping) for v in (left,right)]
        diff = format(values[1]-values[0],"f") if None not in values else None
        evidence[i] = {"quote":quote, "delta":diff, "marks":r["marks"]}
        if diff is not None:
            evidence[i]["values"] = list(map(str,values))
        r["id"] = i
    body = "\n".join(v if isinstance(v,str) else evidence[v["id"]]["quote"] for v in ordered)
    results = "\n".join(v if isinstance(v,str) else
                        f"R{v['id']}  {evidence[v['id']]['quote']}  →  {evidence[v['id']]['delta'] or 'нет сопоставимого значения'}"
                        for v in ordered)
    return body, results, evidence


def selection_results(selection, rows):
    numbers = list(dict.fromkeys(selection.rows))
    if not numbers or any(n not in rows for n in numbers):
        raise ValueError("Выберите номера предметных строк, присутствующие в сравнении.")
    if selection.total is not None and (selection.total not in rows or selection.total in numbers):
        raise ValueError("Проверьте номер отдельной строки итога.")
    result = {"строки":{f"R{n}":(rows[n]["quote"],rows[n]["delta"]) for n in numbers}}
    known = [n for n in numbers if rows[n]["delta"] is not None]
    if known:
        for name,fn in [("максимальная разница",max),("минимальная разница",min),("максимальное изменение по модулю",lambda xs:max(map(abs,xs)))]:
            extreme = fn(Decimal(rows[n]["delta"]) for n in known)
            result[name] = [f"R{n}" for n in known if (abs(Decimal(rows[n]["delta"])) if "модулю" in name else Decimal(rows[n]["delta"]))==extreme]
    if selection.total is not None:
        total = rows[selection.total]
        result["опубликованный итог"] = {f"R{selection.total}":(total["quote"],total["delta"])}
    if selection.additive:
        printed = {n:row["quote"].rsplit(" | ",2)[1:] for n,row in rows.items()}
        grouping = _source_grouping([cell for pair in printed.values() for cell in pair if cell])
        values = [[_value(v,grouping) for v in printed[n]] for n in numbers]
        sums = [sum(column) if None not in column else None for column in zip(*values)]
        result["суммы выбранных строк по столбцам"] = [str(s) if s is not None else None for s in sums]
        result["изменение суммы выбранных строк"] = str(sums[1]-sums[0]) if None not in sums else None
        if selection.total is not None:
            totals = [_value(v,grouping) for v in printed[selection.total]]
            result["опубликованный итог минус сумма выбранных строк"] = [
                str(t-s) if t is not None and s is not None else None for t,s in zip(totals,sums)]
    return result


def answer_table(summary, rows, links, first, second):
    """Render the checked operands and deltas once, with a separate source per row."""
    def cell(text):
        return text.replace("\\","\\\\").replace("|","\\|").replace("[","\\[").replace("]","\\]")
    def number(value):
        return str(value).replace(".",",") if value is not None else "нет данных"
    def row_label(key):
        return cell(rows[int(key[1:])]["quote"].rsplit(" | ",2)[0])
    groups = list(summary["строки"])
    total = list(summary.get("опубликованный итог",{}))
    lines = [f"| Строка | {cell(first)} | {cell(second)} | Изменение |","|---|---:|---:|---:|"]
    for key in [*groups,*total]:
        r = rows[int(key[1:])]
        label,a,b = r["quote"].rsplit(" | ",2)
        lines.append(f"| {cell(label)} | {cell(a) or 'нет данных'} | {cell(b) or 'нет данных'} | {number(r['delta'])} [{links[key]}] |")
    sums = summary.get("суммы выбранных строк по столбцам")
    if sums:
        a,b = [number(v) if v is not None else "неполные данные" for v in sums]
        diff = summary["изменение суммы выбранных строк"]
        lines.append(f"| Сумма выбранных строк | {a} | {b} | {number(diff) if diff is not None else 'вычислить нельзя'} [{links['reconciliation']}] |")
    if len(groups)>1:
        for field,title,sign in [("максимальная разница","Наибольший рост",1),("минимальная разница","Наибольшее снижение",-1)]:
            extremes = summary.get(field,[])
            if extremes and Decimal(rows[int(extremes[0][1:])]["delta"])*sign>0:
                details = ", ".join(f"{row_label(k)} ({number(rows[int(k[1:])]['delta'])}) [{links[k]}]" for k in extremes)
                subset = " среди сопоставимых строк" if any(rows[int(k[1:])]["delta"] is None for k in groups) else ""
                lines.extend(["",f"{title}{subset}: {details}."])
    residuals = summary.get("опубликованный итог минус сумма выбранных строк",[])
    if residuals:
        cells = [f"{cell(label)} ({number(v) if v is not None else 'сверить нельзя'})" for label,v in zip((first,second),residuals)]
        lines.extend(["","Опубликованный итог минус сумма выбранных строк: " + ", ".join(cells) + f" [{links['reconciliation']}]."])
    return "\n".join(lines)


def compare(sid, doc, page_number, first, second):
    path,is_pdf = original(sid,doc,page_number)
    if not is_pdf:
        raise ValueError("Для автоматического сравнения нужны столбцы с текстом в PDF.")
    with pdfplumber.open(path,pages=[page_number]) as pdf:
        return extract(pdf.pages[0],first,second)
