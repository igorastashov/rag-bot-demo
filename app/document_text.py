from __future__ import annotations

import codecs
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
import unicodedata
from xml.etree import ElementTree
from zipfile import ZipFile

from docx import Document
from docx.table import Table
from PIL import Image, ImageOps
import pypdfium2 as pdfium
from striprtf.striprtf import rtf_to_text


class DocumentError(ValueError):
    pass


@dataclass(frozen=True)
class TextPart:
    text: str
    page: int | None = None


@dataclass(frozen=True)
class ExtractedDocument:
    parts: list[TextPart]
    pages: int | None = None
    ocr_pages: int = 0


_pdfium_lock = Lock()
_ocr_workers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ocr")
_text_suffixes = {
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".log", ".json", ".xml",
    ".html", ".htm", ".yaml", ".yml", ".ini", ".rst", ".tex", ".srt",
}
_binary_controls = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_odt_text = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"


def _ocr_image(image: bytes) -> str:
    try:
        result = subprocess.run(
            ["tesseract", "stdin", "stdout", "-l", "rus+eng", "--psm", "3"],
            input=image,
            capture_output=True,
            check=True,
            timeout=60,
            env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        )
    except FileNotFoundError as error:
        raise DocumentError("Для распознавания сканов нужен Tesseract с русским и английским языками.") from error
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise DocumentError("Не удалось распознать одну из страниц PDF.") from error
    return result.stdout.decode("utf-8")


def scan_with_caption(text, width, height, images):
    """A scanned sheet can have a selectable page number or a short caption."""
    return len(text.split()) <= 40 and any(
        (right - left) * (top - bottom) >= 0.4 * width * height
        for left, bottom, right, top in images
    )


def _page_ocr(native, image):
    try:
        recognized = _ocr_image(image)
    except DocumentError:
        if native:
            return native
        raise
    if not native:
        return recognized
    native_lines = {" ".join(line.casefold().split()) for line in native.splitlines()}
    extra = [line for line in recognized.splitlines() if " ".join(line.casefold().split()) not in native_lines]
    return "\n".join([native, *extra])


def _read_pdf_page(pdf, index: int) -> tuple[str, bytes | None]:
    with _pdfium_lock:
        page = pdf[index]
        try:
            text_page = page.get_textpage()
            try:
                text = text_page.get_text_bounded().strip()
            finally:
                text_page.close()
            if text and not scan_with_caption(
                text, *page.get_size(), (obj.get_bounds() for obj in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]))
            ):
                return text, None

            scale = min(220 / 72, 2800 / max(page.get_size()))
            bitmap = page.render(scale=scale, grayscale=True)
            try:
                image = ImageOps.autocontrast(bitmap.to_pil())
                data = BytesIO()
                image.save(data, format="PNG")
                return text, data.getvalue()
            finally:
                bitmap.close()
        finally:
            page.close()


def _extract_image(data: bytes, progress=None) -> ExtractedDocument:
    parts = []
    with Image.open(BytesIO(data)) as image:
        count = getattr(image, "n_frames", 1)
        if progress:
            progress("pages", 0, count)
        for index in range(count):
            image.seek(index)
            if image.width * image.height > 60_000_000:
                raise DocumentError("Изображение слишком велико для распознавания. Уменьшите разрешение.")
            frame = ImageOps.exif_transpose(image).convert("RGBA")
            background = Image.new("RGBA", frame.size, "white")
            background.alpha_composite(frame)
            gray = ImageOps.autocontrast(background.convert("L"))
            gray.thumbnail((4200, 4200))
            encoded = BytesIO()
            gray.save(encoded, format="PNG")
            text = _ocr_workers.submit(_ocr_image, encoded.getvalue()).result()
            parts.append(TextPart(text, index + 1))
            if progress:
                progress("pages", index + 1, count)
    return ExtractedDocument(parts, count, count)


def _extract_pdf(data: bytes, progress=None) -> ExtractedDocument:
    parts = []
    pending = deque()
    ocr_pages = 0
    with _pdfium_lock:
        pdf = pdfium.PdfDocument(data)
        pages = len(pdf)
    try:
        if progress:
            progress("pages", 0, pages)
        for index in range(pages):
            text, image = _read_pdf_page(pdf, index)
            if image is None:
                parts.append(TextPart(text, index + 1))
                if progress:
                    progress("pages", len(parts), pages)
                continue
            if len(pending) == 4:
                page_number, future = pending.popleft()
                parts.append(TextPart(future.result(), page_number))
                if progress:
                    progress("pages", len(parts), pages)
            pending.append((index + 1, _ocr_workers.submit(_page_ocr, text, image)))
            ocr_pages += 1
        for page_number, future in pending:
            parts.append(TextPart(future.result(), page_number))
            if progress:
                progress("pages", len(parts), pages)
    finally:
        for _, future in pending:
            future.cancel()
        with _pdfium_lock:
            pdf.close()
    parts.sort(key=lambda part: part.page or 0)
    return ExtractedDocument(parts, pages, ocr_pages)


def _extract_docx(data: bytes) -> str:
    blocks = []
    for item in Document(BytesIO(data)).iter_inner_content():
        if isinstance(item, Table):
            blocks.extend("\t".join(cell.text for cell in row.cells) for row in item.rows)
        else:
            blocks.append(item.text)
    return "\n".join(blocks)


def _extract_doc(data: bytes) -> str:
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "document.doc"
        path.write_bytes(data)
        try:
            result = subprocess.run(
                ["antiword", "-m", "UTF-8.txt", "-w", "0", str(path)],
                capture_output=True,
                check=True,
                timeout=60,
            )
        except FileNotFoundError as error:
            raise DocumentError("Для открытия DOC нужен Antiword.") from error
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise DocumentError("Не удалось открыть DOC. Попробуйте сохранить файл как DOCX.") from error
        return result.stdout.decode("utf-8")


def _extract_office_archive(data: bytes, suffix: str) -> str:
    with ZipFile(BytesIO(data)) as archive:
        files = archive.infolist()
        if sum(file.file_size for file in files) > 256 * 1024 * 1024:
            raise DocumentError("Распакованный документ превышает 256 МБ.")
        names = archive.namelist()
        if "word/document.xml" in names:
            return _extract_docx(data)
        if "content.xml" in names and suffix == ".odt":
            root = ElementTree.fromstring(archive.read("content.xml"))
            return "\n".join(
                "".join(node.itertext())
                for node in root.iter()
                if node.tag in {_odt_text + "p", _odt_text + "h"}
            )
    raise DocumentError("Поддерживаются архивы Word (DOCX) и OpenDocument (ODT).")


def _decode_text(data: bytes, suffix: str) -> str:
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        if suffix in _text_suffixes:
            return data.decode("cp1251")
        raise


def extract_document(data: bytes, name: str, progress=None) -> ExtractedDocument:
    suffix = Path(name).suffix.lower()
    try:
        if data.lstrip().startswith(b"%PDF-") or suffix == ".pdf":
            result = _extract_pdf(data, progress)
        elif suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"} or (
            data.startswith((b"\x89PNG", b"\xff\xd8\xff", b"II*\x00", b"MM\x00*", b"BM")) or data[8:12] == b"WEBP"
        ):
            result = _extract_image(data, progress)
        elif data.lstrip().startswith(b"{\\rtf"):
            result = ExtractedDocument([TextPart(rtf_to_text(data.decode("latin-1")))])
        elif data.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1") or suffix == ".doc":
            result = ExtractedDocument([TextPart(_extract_doc(data))])
        elif data.startswith(b"PK\x03\x04") or suffix in {".docx", ".odt"}:
            result = ExtractedDocument([TextPart(_extract_office_archive(data, suffix))])
        else:
            text = _decode_text(data, suffix)
            if _binary_controls.search(text):
                raise DocumentError("Формат файла не поддерживается. Загрузите PDF, Word или текстовый файл.")
            result = ExtractedDocument([TextPart(text)])
    except DocumentError:
        raise
    except Exception as error:
        raise DocumentError("Не удалось прочитать документ. Проверьте формат, целостность и защиту файла.") from error

    parts = []
    for part in result.parts:
        text = unicodedata.normalize("NFC", part.text).replace("\r\n", "\n").replace("\x00", "").strip()
        if not text and part.page is not None:
            text = "[Страница с изображением. Текст не распознан.]"
        if text:
            parts.append(TextPart(text, part.page))
    if not parts:
        raise DocumentError("В документе не удалось найти текст.")
    return ExtractedDocument(parts, result.pages, result.ocr_pages)
