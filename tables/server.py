"""Offline single-page conversion on an internal Unix socket."""
import json
import logging
import os
from io import BytesIO
from pathlib import Path
from socketserver import StreamRequestHandler, UnixStreamServer
from time import perf_counter

import pdfplumber
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from rows import build_rows

device = os.getenv("DOCLING_DEVICE", "cpu").lower()
if device not in {"cpu", "cuda"}:
    raise ValueError("DOCLING_DEVICE must be cpu or cuda")
if device == "cuda":
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("DOCLING_DEVICE=cuda requires a CUDA-enabled PyTorch build and an exposed GPU")

options = PdfPipelineOptions(do_ocr=False, do_table_structure=True, artifacts_path=Path("/opt/models"),
                             accelerator_options=AcceleratorOptions(device=device, num_threads=3))
converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


class TableRequest(StreamRequestHandler):
    def handle(self):
        self.request.settimeout(180)
        try:
            size = int(self.rfile.readline(16))
            if not 0 < size <= 200*1024*1024:
                raise ValueError("Invalid page size")
            pdf = self.rfile.read(size)
            if len(pdf) != size:
                raise ValueError("Incomplete PDF")
            started = perf_counter()
            with pdfplumber.open(BytesIO(pdf)) as native:
                if len(native.pages) != 1:
                    raise ValueError("Expected one page")
                page = native.pages[0]
                left, top, right, bottom = page.cropbox
                size = (right-left, bottom-top)
                crop = page.crop(page.cropbox, strict=False)
                words = [(w["text"], w["x0"]-left, w["top"]-top, w["x1"]-left, w["bottom"]-top)
                         for w in crop.extract_words()]
            native_done = perf_counter()
            result = converter.convert(DocumentStream(name="page.pdf", stream=BytesIO(pdf)), max_num_pages=1)
            converted = perf_counter()
            if result.status != ConversionStatus.SUCCESS:
                raise RuntimeError("Conversion incomplete")
            rows = [r for t in result.document.tables for r in build_rows(t, size, words)]
            print(f"table_page device={device} native_s={native_done-started:.3f} "
                  f"docling_s={converted-native_done:.3f} grounding_s={perf_counter()-converted:.3f} "
                  f"rows={len(rows)}", flush=True)
            response = {"rows": rows}
        except Exception:
            logging.exception("Page conversion failed")
            response = {"error": "Не удалось разобрать таблицы на странице."}
        self.wfile.write(json.dumps(response, ensure_ascii=False).encode()+b"\n")


if __name__ == "__main__":
    socket_path = Path("/ipc/tables.sock")
    socket_path.unlink(missing_ok=True)
    with UnixStreamServer(str(socket_path), TableRequest) as server:
        os.chmod(socket_path, 0o666)
        server.serve_forever()
