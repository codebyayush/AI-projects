import sys
from pathlib import Path

from docx import Document

from fs_tools import list_files, read_file, search_in_file, write_file


def test_read_file_txt_success(tmp_path: Path) -> None:
    path = tmp_path / "resume.txt"
    path.write_text("Jane Doe\nSenior Python Engineer", encoding="utf-8")

    result = read_file(str(path))

    assert result["success"] is True
    assert result["filename"] == "resume.txt"
    assert result["file_type"] == ".txt"
    assert "Jane Doe" in result["content"]


def test_read_file_docx_success(tmp_path: Path) -> None:
    path = tmp_path / "resume.docx"
    document = Document()
    document.add_paragraph("Alex Chen")
    document.add_paragraph("Lead Data Scientist")
    document.save(path)

    result = read_file(str(path))

    assert result["success"] is True
    assert result["file_type"] == ".docx"
    assert "Lead Data Scientist" in result["content"]


def test_read_file_pdf_success(tmp_path: Path) -> None:
    path = tmp_path / "resume.pdf"
    path.write_bytes(b"%PDF-1.4\nResume PDF content for testing")

    result = read_file(str(path))

    assert result["success"] is True
    assert result["file_type"] == ".pdf"
    assert "Resume PDF" in result["content"]


def test_read_file_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "missing.txt"

    result = read_file(str(missing))

    assert result["success"] is False
    assert result["error"] == "File not found"


def test_read_file_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.txt"
    path.write_text("", encoding="utf-8")

    result = read_file(str(path))

    assert result["success"] is True
    assert result["content"] == ""


def test_read_file_unsupported_extension(tmp_path: Path) -> None:
    path = tmp_path / "notes.bin"
    path.write_text("binary data", encoding="utf-8")

    result = read_file(str(path))

    assert result["success"] is False
    assert "unsupported" in result["error"].lower()


def test_search_in_file_keyword(tmp_path: Path) -> None:
    path = tmp_path / "search.txt"
    path.write_text("Python is powerful. Python is versatile.", encoding="utf-8")

    result = search_in_file(str(path), "python")

    assert result["success"] is True
    assert result["count"] == 2
    assert len(result["matches"]) == 2
    assert "Python" in result["matches"][0]["match"]


def test_list_files_recursive_and_filter(tmp_path: Path) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    (tmp_path / "alpha.txt").write_text("one", encoding="utf-8")
    (nested / "beta.txt").write_text("two", encoding="utf-8")
    (nested / "gamma.pdf").write_bytes(b"pdf")

    files = list_files(str(tmp_path), extension=".txt")

    names = [item["name"] for item in files]
    assert names == ["alpha.txt", "beta.txt"]
    assert all(item["extension"] == ".txt" for item in files)


def test_list_files_missing_directory(tmp_path: Path) -> None:
    result = list_files(str(tmp_path / "missing"))

    assert result == []


def test_write_file_creates_directories_and_overwrites(tmp_path: Path) -> None:
    destination = tmp_path / "nested" / "output.txt"

    result = write_file(str(destination), "hello world")

    assert result["success"] is True
    assert destination.exists()
    assert destination.read_text(encoding="utf-8") == "hello world"
    assert result["bytes_written"] == len("hello world".encode("utf-8"))


def test_write_file_invalid_path(tmp_path: Path) -> None:
    result = write_file("", "content")

    assert result["success"] is False
    assert "invalid" in result["error"].lower()
