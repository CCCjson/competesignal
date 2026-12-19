"""Stage 1: find every competitor document and route it to text or vision."""

import hashlib
import io
import json
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import docx
import openpyxl
import pymupdf
from docx.table import Table
from PIL import Image as PillowImage

from competesignal.config import Config
from competesignal.llm import Image
from competesignal.llm.store import write_atomic

MIN_TEXT_CHARS = 50
RENDER_DPI = 200
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
MEDIA_SUFFIX = {"image/png": ".png", "image/jpeg": ".jpg"}
EXPECTED_DOCUMENTS = 200
EXPECTED_ROUTES = {"text": 171, "vision": 29}


class DataError(Exception):
    """The supplied data does not match what the design relies on."""


@dataclass(frozen=True)
class Document:
    """One ingested document. relative_path is for traceability and never reaches a model."""

    doc_id: str
    relative_path: str
    route: str
    n_chars: int
    n_pages: int
    image_size: tuple[int, int] | None
    content_path: str

    @cached_property
    def content(self) -> str | Image:
        path = Path(self.content_path)
        if self.route == "text":
            return path.read_text(encoding="utf-8")
        data = path.read_bytes()
        return Image(data, image_media_type(data))


def image_media_type(data: bytes) -> str:
    """Identify an image by its first bytes, because a file extension can be wrong."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    raise DataError("Unsupported image format")


def _docx_text(path: Path) -> str:
    lines = []
    for block in docx.Document(str(path)).iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                lines.append(" | ".join(cell.text.strip() for cell in row.cells))
        else:
            lines.append(block.text)
    return "\n".join(lines)


def _xlsx_text(path: Path) -> str:
    book = openpyxl.load_workbook(path, data_only=True)
    lines = [
        " | ".join(str(value) for value in row if value is not None)
        for sheet in book.worksheets
        for row in sheet.iter_rows(values_only=True)
    ]
    return "\n".join(line for line in lines if line)


def _pdf_image(pdf: pymupdf.Document) -> bytes:
    """Return the embedded scan at native size, or a rendered page if there is no single one."""
    if pdf.page_count != 1:
        raise DataError("An image-only PDF must have one page")
    images = pdf[0].get_images()
    if len(images) == 1:
        data = pdf.extract_image(images[0][0])["image"]
        try:
            image_media_type(data)
            return data
        except DataError:
            pass
    return pdf[0].get_pixmap(dpi=RENDER_DPI).tobytes("png")


def _check_image(data: bytes) -> tuple[int, int]:
    """Reject metadata that could carry a file name to a model, and return the size."""
    with PillowImage.open(io.BytesIO(data)) as image:
        # Metadata can follow the pixels, so the whole file is read before the check.
        image.load()
        harmless = {"jfif", "jfif_version", "jfif_unit", "jfif_density", "dpi"}
        if extra := set(image.info) - harmless:
            raise DataError(f"Image carries metadata: {sorted(extra)}")
        return image.size


def read_source(path: Path) -> tuple[str, bytes | None, int]:
    """Return (text, image bytes, pages). Image bytes are set only for the vision route."""
    suffix = path.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return "", path.read_bytes(), 1
    if suffix == ".docx":
        text, pages, pdf = _docx_text(path), 1, None
    elif suffix == ".xlsx":
        text, pages, pdf = _xlsx_text(path), 1, None
    elif suffix == ".txt":
        text, pages, pdf = path.read_text(encoding="utf-8"), 1, None
    elif suffix == ".pdf":
        pdf = pymupdf.open(path)
        text, pages = "\n".join(page.get_text() for page in pdf), pdf.page_count
    else:
        raise DataError(f"Unsupported file type: {path.name}")
    if len("".join(text.split())) >= MIN_TEXT_CHARS:
        return text, None, pages
    if pdf is None:
        raise DataError(f"No readable text in {path.name}")
    return text, _pdf_image(pdf), pages


def ingest(config: Config, limit: int | None = None) -> list[Document]:
    """Read all documents, store their model input and write the manifest."""
    source = config.paths.data / "competitor_docs"
    output = config.paths.outputs / "ingest"
    paths = sorted(
        path for path in source.rglob("*") if path.is_file() and not path.name.startswith(".")
    )
    documents = []
    for path in paths[:limit]:
        doc_id = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        text, image, pages = read_source(path)
        folder = output / "content"
        folder.mkdir(parents=True, exist_ok=True)
        if image is None:
            target, size = folder / f"{doc_id}.txt", None
            target.write_text(text, encoding="utf-8")
        else:
            size = _check_image(image)
            target = folder / f"{doc_id}{MEDIA_SUFFIX[image_media_type(image)]}"
            target.write_bytes(image)
        documents.append(
            Document(
                doc_id=doc_id,
                relative_path=path.relative_to(source).as_posix(),
                route="text" if image is None else "vision",
                n_chars=len("".join(text.split())),
                n_pages=pages,
                image_size=size,
                content_path=str(target),
            )
        )
    if len({document.doc_id for document in documents}) != len(documents):
        raise DataError("Two documents have identical content")
    if limit is None:
        _check_counts(documents)
    root = config.paths.outputs.parent
    lines = [
        json.dumps(
            {
                **asdict(document),
                "content_path": Path(document.content_path).relative_to(root).as_posix(),
            }
        )
        for document in documents
    ]
    write_atomic(output / "manifest.jsonl", "\n".join(lines) + "\n")
    return documents


def _check_counts(documents: list[Document]) -> None:
    routes = {
        route: sum(document.route == route for document in documents) for route in EXPECTED_ROUTES
    }
    if len(documents) != EXPECTED_DOCUMENTS or routes != EXPECTED_ROUTES:
        raise DataError(f"Expected {EXPECTED_ROUTES}, found {routes} in {len(documents)} files")
