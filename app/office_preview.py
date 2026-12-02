"""Paginate office files locally so diagrams, tables and paragraph styling survive."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, NamedTemporaryFile
from threading import Lock
import json
import re

import pypdfium2 as pdfium

from .document_text import DocumentError, _pdfium_lock
from .passages import folder

SUFFIXES = {".doc", ".docx", ".rtf", ".odt"}
_preview_lock = Lock()


def legacy_pages(sid, doc, excerpt):
    directory = folder(sid) / doc
    info = json.loads((directory / "document.json").read_text(encoding="utf-8"))
    if Path(info["name"]).suffix.lower() not in SUFFIXES:
        raise ValueError("У файла нет офисного представления")
    path = directory / "preview.pdf"
    with _preview_lock:
        if not path.is_file():
            data = preview_pdf((directory / "original").read_bytes(), info["name"])
            with NamedTemporaryFile(dir=directory, delete=False) as pending:
                pending.write(data)
            Path(pending.name).replace(path)
    words = re.findall(r"\w+", excerpt.casefold())
    phrases = [" ".join(words[i:i+5]) for i in range(0, min(len(words), 100), 5)]
    best, matched = 1, 0
    with _pdfium_lock, pdfium.PdfDocument(path) as document:
        count = len(document)
        for i in range(count):
            page = document[i]
            text = page.get_textpage()
            try:
                normalized = " ".join(re.findall(r"\w+", text.get_text_bounded().casefold()))
            finally:
                text.close()
                page.close()
            hits = sum(phrase in normalized for phrase in phrases)
            if hits > matched:
                best, matched = i + 1, hits
    return {"pages": count, "page": best}


def preview_pdf(data, name):
    ext = Path(name).suffix.lower()
    if ext not in SUFFIXES:
        return None
    with TemporaryDirectory() as temp:
        root = Path(temp)
        profile = root / "profile"
        settings = profile / "user"
        settings.mkdir(parents=True)
        (settings / "registrymodifications.xcu").write_text(
            '<?xml version="1.0"?><oor:items xmlns:oor="http://openoffice.org/2001/registry">'
            '<item oor:path="/org.openoffice.Office.Common/Security/Scripting">'
            '<prop oor:name="MacroSecurityLevel" oor:op="fuse"><value>3</value></prop></item></oor:items>')
        source = root / ("document" + ext)
        source.write_bytes(data)
        try:
            subprocess.run(["soffice", "-env:UserInstallation=" + profile.as_uri(), "--headless",
                            "--norestore", "--convert-to", "pdf:writer_pdf_Export", "--outdir", temp, str(source)],
                           capture_output=True, timeout=80, check=True, cwd=temp)
        except (OSError, subprocess.SubprocessError) as exc:
            raise DocumentError("Не удалось подготовить постраничный просмотр офисного документа.") from exc
        pdf = root / "document.pdf"
        if not pdf.is_file():
            raise DocumentError("Не удалось подготовить постраничный просмотр офисного документа.")
        return pdf.read_bytes()
