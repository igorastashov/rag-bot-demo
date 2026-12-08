"""Verify decimal prefixes against the printed measurement at its actual position."""
import re


_PREFIXES = {
    3: r"тыс(?:\.|яч(?:а|и|у|ей|ами|ах)?)?|thousands?",
    6: r"млн\.?|миллион(?:а|ов|ы|ам|ами|ах)?|millions?|mn",
    9: r"млрд\.?|миллиард(?:а|ов|ы|ам|ами|ах)?|billions?|bn",
    12: r"трлн\.?|триллион(?:а|ов|ы|ам|ами|ах)?|trillions?",
}
PREFIX = re.compile(r"(?<!\w)(?:" + "|".join(f"(?P<p{n}>{s})" for n,s in _PREFIXES.items()) + r")(?!\w)", re.I)
_CURRENCIES = {"RUB":r"₽|rub\b|руб(?:\.|ль|ля|лей|лях)?(?!\w)",
               "USD":r"usd\b|us\$|долл(?:\.|ар(?:а|ов)?)?\s*сша\b|us dollars?\b",
               "EUR":r"€|eur\b|евро\b|euros?\b", "GBP":r"£|gbp\b", "CNY":r"cny\b|юан(?:ь|я|ей)\b"}
_CURRENCY = re.compile("|".join(f"(?P<{code}>{pattern})" for code,pattern in _CURRENCIES.items()),re.I)


def currency(text):
    match = _CURRENCY.match(text.lstrip())
    return match.lastgroup if match else None


def prefix_exponent(text):
    """Return a declared prefix only at the beginning of a result unit."""
    m = PREFIX.match(text.strip())
    return int(m.lastgroup[1:]) if m else 0


def printed_prefix(body, token, quote_span, structured_row):
    """An adjacent prefix, or the unit in the same canonical row as the value.

    Page titles or magnitude words elsewhere in the paragraph are not a unit
    binding. Cross-line adjacency must occur inside the supplied exact quote.
    """
    tail = body[token.end():]
    space = re.match(r"\s*",tail).end()
    suffix = PREFIX.match(body,token.end()+space)
    if suffix and ("\n" not in tail[:space] or suffix.end()<=quote_span[1]):
        after = body[suffix.end():].split("\n",1)[0]
        # "2 million 400 thousand" is one composite quantity; a second
        # magnitude in a denominator likewise precludes a one-prefix shift.
        following = PREFIX.search(after)
        if following and (re.fullmatch(r"[\s\d.,]+",after[:following.start()]) or
                          re.fullmatch(r"[\w. ]{0,14}\s*(?:/|per |на )\s*",after[:following.start()],re.I)):
            return None
        return suffix
    start = body.rfind("\n",0,token.start())+1
    end = body.find("\n",token.end())
    end = len(body) if end<0 else end
    line = body[start:end]
    if not structured_row or " | " not in line or body[start:token.start()].rfind(" | ")<0:
        return None
    cells = line.split(" | ")
    if cells[-1].strip() != token[0]:
        return None
    # A row label may itself mention another measurement. Only the column
    # header(s) and their units establish the scale of the final numeric cell.
    lo = start+len(cells[0])+3
    hi = end-len(cells[-1])-3
    names = list(PREFIX.finditer(body,lo,hi))
    if len(names)==1 and not re.search(r"\d[ \t\u00a0]*$",body[lo:names[0].start()]):
        return names[0]
    return None


def layout_prefix(body, token):
    """Bind the table's caption unit to a value under an aligned year heading.

    Only the original fixed-width layout qualifies. Captions from the adjacent
    panel and columns with their own units cannot establish this cell's scale.
    """
    row_start = body.rfind("\n",0,token.start())+1
    previous = body[max(0,row_start-5000):row_start].splitlines(keepends=True)[-20:]
    offset = row_start-sum(map(len,previous))
    lines = []
    for line in previous:
        lines.append((offset,line.rstrip()))
        offset += len(line)
    if not lines:
        return None
    col = (token.start()+token.end())/2-row_start
    cells = re.finditer(r"\S+(?: \S+)*", body[row_start:token.start()].rstrip())
    labels = [c for c in cells if any(ch.isalpha() for ch in c[0])]
    if not labels:
        return None
    label = labels[-1]
    if re.search(r"[%‰,/()]|(?:^|\s)[xх×](?:$|\s)",label[0],re.I):
        return None
    year = re.compile(r"(?<![\w/])(?:19|20)\d\d(?![\w/])")
    for h in range(len(lines)-1,-1,-1):
        head_offset,head = lines[h]
        headings = list(year.finditer(head))
        if len(headings)<2:
            continue
        columns = [(m.start()+m.end())/2 for m in headings]
        nearest = min(range(len(columns)),key=lambda i:abs(columns[i]-col))
        anchor = headings[nearest]
        spacing = min(abs(columns[nearest]-x) for i,x in enumerate(columns) if i!=nearest)
        name = next((c for c in re.finditer(r"\S+(?: \S+)*",head) if
                     abs(c.start()-label.start())<=2 and any(ch.isalpha() for ch in c[0])),None)
        if (not name or name.end()>anchor.start() or abs(columns[nearest]-col)>.45*spacing
                or head[anchor.end():].lstrip().startswith(("%","‰"))):
            return None
        # A new caption beneath the column headers ends their scope.
        if any(PREFIX.search(line[label.start():]) or
               (line[label.start():].strip() and any(c.isalpha() for c in line[label.start():])
                and not any(c.isdigit() for c in line[headings[0].start()-2:]))
               for _,line in lines[h+1:]):
            return None
        for caption_offset,line in reversed(lines[max(0,h-4):h]):
            start = len(line)-len(line.lstrip())
            if not line or abs(start-label.start())>2:
                # Extra headings over the selected column may change its unit.
                if line[max(0,anchor.start()-1):anchor.end()].strip():
                    return None
                continue
            prefixes = list(PREFIX.finditer(body,caption_offset+start,caption_offset+len(line)))
            if len(prefixes)!=1:
                return None
            prefix = prefixes[0]
            local = prefix.start()-caption_offset
            if (not re.search(r"[,\[(]\s*$",line[:local]) or len(line[local:])>35
                    or re.search(r"[%‰/\d]",line[prefix.end()-caption_offset:])):
                return None
            return (prefix, (caption_offset+start,caption_offset+len(line)),
                    (head_offset+name.start(),head_offset+anchor.end()), row_start+label.start())
        return None
    return None
