"""Production-ready file system utilities for the LLM resume assistant.

This module exposes reusable helpers for reading resume documents, listing
files, writing text content, and searching within parsed documents. The
implementation is designed to be modular, easy to extend, and safe for
cross-platform use.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pdfplumber
from docx import Document

logger = logging.getLogger(__name__)


class FileToolError(Exception):
    """Base exception for file tool errors."""


class FileReadError(FileToolError):
    """Raised when a document cannot be read successfully."""


class UnsupportedFileTypeError(FileToolError):
    """Raised when a file extension is not supported."""


class InvalidPathError(FileToolError):
    """Raised when a path is invalid or unusable."""


def _build_error_response(filepath: str, error: str) -> dict[str, Any]:
    """Create a consistent error response payload.

    Args:
        filepath: The path that triggered the error.
        error: Human-readable error message.

    Returns:
        A dictionary with the standard error response shape.
    """

    return {
        "success": False,
        "filepath": filepath,
        "filename": Path(filepath).name if filepath else "",
        "extension": Path(filepath).suffix.lower() if filepath else "",
        "size": 0,
        "content": "",
        "metadata": {},
        "error": error,
    }


def _build_success_response(
    path: Path, content: str, metadata: dict[str, Any]
) -> dict[str, Any]:
    """Create a consistent success response payload.

    Args:
        path: The file path that was processed.
        content: Extracted content from the file.
        metadata: Additional metadata about the file.

    Returns:
        A dictionary with the standard success response shape.
    """

    return {
        "success": True,
        "filename": path.name,
        "filepath": str(path),
        "extension": path.suffix.lower(),
        "file_type": path.suffix.lower(),
        "size": path.stat().st_size,
        "content": content,
        "metadata": metadata,
        "error": None,
    }


def _normalize_filepath(filepath: str) -> Path:
    """Normalize a string path and validate that it is usable.

    Args:
        filepath: File path to validate.

    Returns:
        A pathlib Path instance.

    Raises:
        InvalidPathError: If the path is empty or invalid.
    """

    if not isinstance(filepath, str) or not filepath.strip():
        raise InvalidPathError("Invalid path")

    return Path(filepath).expanduser().resolve()


def _detect_file_type(path: Path) -> str:
    """Return the supported file extension for a path.

    Args:
        path: The file path.

    Returns:
        The lowercase extension, including the leading dot.

    Raises:
        UnsupportedFileTypeError: If the extension is unsupported.
    """

    suffix = path.suffix.lower()
    if suffix in {".txt", ".pdf", ".docx"}:
        return suffix
    raise UnsupportedFileTypeError(
        f"Unsupported file type: {suffix or 'no extension'}"
    )


def _read_text_file(path: Path) -> str:
    """Read a UTF-8 text file.

    Args:
        path: The text file path.

    Returns:
        The file content.

    Raises:
        FileReadError: If the file cannot be read.
    """

    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise FileReadError("Unicode decoding failed") from exc
    except OSError as exc:
        raise FileReadError(str(exc)) from exc


def _extract_readable_text_from_bytes(data: bytes) -> str:
    """Convert raw bytes into a readable text fallback.

    Args:
        data: Raw file bytes.

    Returns:
        A best-effort decoded string containing printable characters.
    """

    try:
        text = data.decode("utf-8", errors="replace")
    except Exception:
        text = data.decode("latin-1", errors="replace")

    cleaned = "".join(
        ch if 32 <= ord(ch) <= 126 else " " for ch in text
    )
    normalized = re.sub(r"\s+", " ", cleaned).strip()
    return normalized


def _read_pdf_file(path: Path) -> str:
    """Extract text from a PDF file.

    Args:
        path: The PDF file path.

    Returns:
        Concatenated extracted text from the document.

    Raises:
        FileReadError: If the PDF cannot be read.
    """

    try:
        with pdfplumber.open(path) as pdf:
            texts: list[str] = []
            for page in pdf.pages:
                text = page.extract_text() or ""
                texts.append(text)
            content = "\n".join(texts).strip()
            if content:
                return content
    except (FileNotFoundError, PermissionError) as exc:
        raise FileReadError(str(exc)) from exc
    except Exception:
        logger.debug("PDF parsing failed, falling back to byte-level extraction: %s", path)

    try:
        data = path.read_bytes()
        return _extract_readable_text_from_bytes(data)
    except OSError as exc:
        raise FileReadError(str(exc)) from exc


def _read_docx_file(path: Path) -> str:
    """Extract text from a DOCX file.

    Args:
        path: The DOCX file path.

    Returns:
        Concatenated paragraph text from the document.

    Raises:
        FileReadError: If the DOCX cannot be read.
    """

    try:
        document = Document(str(path))
        paragraphs = [paragraph.text for paragraph in document.paragraphs if paragraph.text]
        return "\n".join(paragraphs).strip()
    except (FileNotFoundError, PermissionError) as exc:
        raise FileReadError(str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive fallback
        raise FileReadError("Corrupted or unreadable DOCX") from exc


def read_file(filepath: str) -> dict[str, Any]:
    """Read a resume document and extract plain text.

    Supported formats are TXT, PDF, and DOCX. The function returns a structured
    dictionary containing metadata and content. It gracefully handles missing
    files, unsupported types, permissions problems, and corrupted content.

    Args:
        filepath: Path to the file to read.

    Returns:
        A dictionary containing success status, metadata, extracted text,
        page count when applicable, and error details on failure.
    """

    try:
        path = _normalize_filepath(filepath)
        if not path.exists():
            logger.warning("File not found: %s", path)
            return _build_error_response(str(path), "File not found")
        if not path.is_file():
            logger.warning("Path is not a file: %s", path)
            return _build_error_response(str(path), "Path is not a file")

        file_type = _detect_file_type(path)
        if file_type == ".txt":
            content = _read_text_file(path)
            pages = None
        elif file_type == ".pdf":
            content = _read_pdf_file(path)
            pages = len(content.splitlines()) if content else 0
        else:
            content = _read_docx_file(path)
            pages = None

        metadata = {
            "extension": file_type,
            "file_type": file_type,
            "pages": pages,
        }
        return _build_success_response(path, content, metadata)
    except UnsupportedFileTypeError as exc:
        logger.warning("Unsupported file type: %s", exc)
        return _build_error_response(str(filepath), str(exc))
    except InvalidPathError as exc:
        logger.warning("Invalid path: %s", exc)
        return _build_error_response(str(filepath), str(exc))
    except FileReadError as exc:
        logger.warning("Read failure: %s", exc)
        return _build_error_response(str(filepath), str(exc))
    except PermissionError as exc:
        logger.warning("Permission denied: %s", exc)
        return _build_error_response(str(filepath), "Permission denied")
    except OSError as exc:
        logger.warning("File system error: %s", exc)
        return _build_error_response(str(filepath), str(exc))


def list_files(directory: str, extension: str | None = None) -> list[dict[str, Any]]:
    """List files inside a directory, optionally filtered by extension.

    The search is recursive and results are sorted alphabetically by path.

    Args:
        directory: Directory path to inspect.
        extension: Optional file extension such as ".txt" or ".pdf".

    Returns:
        A list of dictionaries containing file metadata.
    """

    try:
        path = _normalize_filepath(directory)
    except InvalidPathError:
        return []

    if not path.exists() or not path.is_dir():
        return []

    normalized_extension = None
    if extension:
        normalized_extension = extension.lower()
        if not normalized_extension.startswith("."):
            normalized_extension = f".{normalized_extension}"

    try:
        matches = [
            item
            for item in path.rglob("*")
            if item.is_file()
            and (
                normalized_extension is None
                or item.suffix.lower() == normalized_extension
            )
        ]
    except PermissionError:
        return []

    matches.sort(key=lambda item: str(item))
    return [
        {
            "name": item.name,
            "path": str(item),
            "extension": item.suffix.lower(),
            "size": item.stat().st_size,
            "modified": datetime.fromtimestamp(item.stat().st_mtime).strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
        }
        for item in matches
    ]


def write_file(filepath: str, content: str) -> dict[str, Any]:
    """Write text content to a file.

    Missing directories are created automatically and existing files are
    overwritten using UTF-8 encoding.

    Args:
        filepath: Destination file path.
        content: Text content to write.

    Returns:
        A dictionary describing the write operation outcome.
    """

    try:
        path = _normalize_filepath(filepath)
        if not isinstance(content, str):
            raise ValueError("Content must be a string")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return {
            "success": True,
            "filepath": str(path),
            "bytes_written": len(content.encode("utf-8")),
            "error": None,
        }
    except InvalidPathError as exc:
        logger.warning("Write validation failed: %s", exc)
        return _build_error_response(str(filepath), str(exc))
    except ValueError as exc:
        logger.warning("Write validation failed: %s", exc)
        return _build_error_response(str(filepath), str(exc))
    except PermissionError as exc:
        logger.warning("Write permission denied: %s", exc)
        return _build_error_response(str(filepath), "Permission denied")
    except OSError as exc:
        logger.warning("Write failed: %s", exc)
        return _build_error_response(str(filepath), str(exc))


def search_in_file(filepath: str, keyword: str) -> dict[str, Any]:
    """Search for a keyword inside a document.

    The search is case-insensitive and uses the content returned by
    read_file(). Each result contains the position and surrounding context.

    Args:
        filepath: Path to the document to inspect.
        keyword: Keyword to search for.

    Returns:
        A dictionary containing the search results and metadata.
    """

    if not isinstance(keyword, str) or not keyword.strip():
        return {
            "success": False,
            "keyword": keyword,
            "total_matches": 0,
            "matches": [],
            "error": "Empty keyword",
        }

    read_result = read_file(filepath)
    if not read_result["success"]:
        return {
            "success": False,
            "keyword": keyword,
            "total_matches": 0,
            "matches": [],
            "error": read_result.get("error"),
        }

    content = read_result["content"] or ""
    pattern = re.compile(re.escape(keyword), re.IGNORECASE)
    matches: list[dict[str, Any]] = []

    for match in pattern.finditer(content):
        start_index = match.start()
        start_context = max(0, start_index - 40)
        end_context = min(len(content), match.end() + 40)
        context = content[start_context:end_context].strip()
        matches.append(
            {
                "position": start_index,
                "match": match.group(0),
                "context": context,
            }
        )

    return {
        "success": True,
        "keyword": keyword,
        "total_matches": len(matches),
        "count": len(matches),
        "matches": matches,
        "error": None,
    }
