"""Cited tables produced by column comparisons during a single answer."""
from dataclasses import dataclass
import re

from .agent_tools import Citation
from .column_comparison import answer_table, selection_results


@dataclass
class TableSection:
    text: str
    citations: list
    summary: dict


class ComparisonAnswers:
    def __init__(self):
        self.rows = {}
        self.sections = {}
        self.ready_marker = None

    def make_section(self, choice, evidence, hit, action, record):
        summary = selection_results(choice, evidence)
        links, citations = {}, []
        number = hit["number"]
        keys = [*summary["строки"], *summary.get("опубликованный итог", {})]
        for key in keys:
            row_id = int(key[1:])
            row = evidence[row_id]
            row_source = record({**hit, "focus":hit["focus"]+" · "+key,
                                 "table":hit["preview"]+"\n"+row["quote"], "text":row["quote"], "preview":row["quote"]})
            row_number = row_source["number"]
            links[key] = row_number
            self.rows[row_number] = {row_id:row}
            citations.append(Citation(doc_id=action.document, source=row_number, quote=row["quote"]))
        links["reconciliation"] = number
        text = answer_table(summary,evidence,links,action.first,action.second)
        if f"[{number}]" in text:
            citations += [ref.model_copy(update={"source":number}) for ref in citations]
        marker = "{{S"+str(number)+"}}"
        self.sections[marker] = TableSection(text,citations,summary)
        if choice.covers_question and len(self.sections)==1:
            self.ready_marker = marker
        return {**summary, "готовая таблица для ответа":f"Вставь {marker} в finish.answer. Значения, сверка итогов и ссылки будут добавлены автоматически."}

    def expand(self, action):
        text = action.answer
        included, added = [], []
        for marker, section in self.sections.items():
            if marker in text:
                text = text.replace(marker,section.text)
                included.append(section.summary)
                added.extend(section.citations)
        if re.search(r"\{\{S\d+\}\}",text):
            raise ValueError("Используйте только маркер таблицы из результата сравнения.")
        if added:
            authored = {int(left or right) for left,right in re.findall(r"\[S?(\d+)\]|\(S(\d+)\)", action.answer)}
            supplied = [c for c in action.citations if c.source in authored]
            action = action.model_copy(update={"answer":text, "citations":[*supplied,*added]})
        return action, included

    def resolve(self, citations, linked):
        resolved, selected = [], {}
        for cite in citations:
            if cite.source not in linked:
                continue
            rows = self.rows.get(cite.source,{})
            key = re.fullmatch(r"R([1-9]\d*)",cite.quote.strip(),re.I)
            if rows and key:
                row = rows.get(int(key[1]))
                if row is None:
                    raise ValueError("Номер строки отсутствует в сравнении столбцов.")
                cite = cite.model_copy(update={"quote":row["quote"]})
            for row in rows.values():
                if row["quote"] == cite.quote:
                    selected.setdefault(cite.source,[]).append(row)
            resolved.append(cite)
        return resolved, selected

    @staticmethod
    def attach_marks(sources, selected):
        for n, rows in selected.items():
            marks = sources[n-1].setdefault("evidence_marks",[])
            for row in rows:
                for mark in row["marks"]:
                    if mark not in marks:
                        marks.append(mark)
