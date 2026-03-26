"""PDF document parsing using Docling."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def parse_pdf(path: str | Path) -> str:
    """Parse a single PDF file and return its text content as markdown.

    Parameters
    ----------
    path:
        Path to a PDF file.

    Returns
    -------
    str
        Extracted text in markdown format (preserves tables, headings, etc.).
    """
    from docling.document_converter import DocumentConverter

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    logger.info("Parsing PDF: %s", path.name)
    converter = DocumentConverter()
    result = converter.convert(str(path))
    return result.document.export_to_markdown()


def parse_pdf_directory(directory: str | Path, glob: str = "*.pdf") -> list[dict]:
    """Parse all PDFs in a directory and return a list of documents.

    Parameters
    ----------
    directory:
        Path to a directory containing PDF files.
    glob:
        Glob pattern to match PDF files. Defaults to ``"*.pdf"``.

    Returns
    -------
    list[dict]
        Each dict has keys ``text`` (extracted markdown), ``filename``,
        and ``path``.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    pdf_files = sorted(directory.glob(glob))
    if not pdf_files:
        logger.warning("No PDF files found in %s", directory)
        return []

    logger.info("Found %d PDF files in %s", len(pdf_files), directory)

    documents = []
    for pdf_path in pdf_files:
        try:
            text = parse_pdf(pdf_path)
            documents.append({
                "text": text,
                "filename": pdf_path.name,
                "path": str(pdf_path),
            })
        except Exception as e:
            logger.error("Failed to parse %s: %s", pdf_path.name, e)

    logger.info("Successfully parsed %d / %d PDFs", len(documents), len(pdf_files))
    return documents
