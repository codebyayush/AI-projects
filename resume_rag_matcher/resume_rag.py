"""Resume RAG document processing and embedding pipeline.

This module loads resume files from the repository's legacy file tool stack,
chunks text into meaningful sections, extracts metadata and saves vector
embeddings to a local ChromaDB collection.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

try:
    import chromadb
except Exception:  # pragma: no cover - optional at import time
    chromadb = None

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None

# The original Mileage 1 project is in a sibling folder. Import its file tools.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
FS_TOOLS_DIR = PROJECT_ROOT / "llm-file-assistant"
if str(FS_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(FS_TOOLS_DIR))

from fs_tools import list_files, read_file  # type: ignore



RESUME_DIR = Path(__file__).resolve().parent / "resumes"
VECTOR_DB_DIR = Path(__file__).resolve().parent / ".rag_store"
COLLECTION_NAME = "resume_collection"


SECTION_PATTERN = re.compile(
    r"(?im)^\s*(education|experience|skills|projects|certifications|summary|work history|training|technical skills)\s*:?\s*$"
)


def normalize_text(text: str) -> str:
    """Normalize whitespace for chunking and search."""
    return re.sub(r"\s+", " ", text or "").strip()


def extract_name(text: str) -> str | None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None

    first_line = lines[0]
    if re.search(r"\b[A-Z][a-z]+\b", first_line) or len(first_line.split()) >= 2:
        return first_line
    return None


def extract_skills(text: str) -> list[str]:
    """Return a practical list of skills from common resume signal words."""
    skill_map = [
        "python",
        "sql",
        "java",
        "javascript",
        "react",
        "machine learning",
        "ai",
        "data science",
        "aws",
        "azure",
        "docker",
        "kubernetes",
        "etl",
        "spark",
        "pandas",
        "numpy",
        "tableau",
        "tensorflow",
        "pytorch",
        "llm",
        "rag",
        "nlp",
        "power bi",
        "go",
        "c#",
    ]
    lowered = text.lower()
    found = [skill for skill in skill_map if skill in lowered]
    return sorted(set(found), key=lambda item: len(item), reverse=True)


def extract_experience_years(text: str) -> str:
    """Best-effort experience-year extraction."""
    years_patterns = [
        r"(\d+\+?)\s*years?\s*(?:of\s*)?experience",
        r"(\d+\+?)\s*years?",
        r"(\d+)\s*months?",
    ]
    for pattern in years_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            value = match.group(1)
            if "month" in match.group(0).lower():
                return f"{value} months"
            return value
    return "0+ years"


def extract_education(text: str) -> str | None:
    lines = text.splitlines()
    education_lines = []
    for line in lines:
        if re.search(r"\b(bachelor|master|phd|mba|b\.tech|m\.tech|degree|university|college|school)\b", line, re.IGNORECASE):
            education_lines.append(line.strip())
    return "; ".join(education_lines[:3]) if education_lines else None


def extract_metadata(resume_text: str, path: str) -> dict[str, Any]:
    """Extract structured fields required by the assignment."""
    return {
        "candidate_name": extract_name(resume_text) or Path(path).stem,
        "name": extract_name(resume_text) or Path(path).stem,
        "skills": extract_skills(resume_text),
        "experience_years": extract_experience_years(resume_text),
        "education": extract_education(resume_text),
        "resume_path": path,
    }


def section_based_chunk(text: str) -> list[str]:
    """Chunk a resume while preserving the common section names.

    The splitter is naive but stable and works for plain-text resumes extracted by
    the fs_tools utilities.
    """
    lines = text.splitlines()
    chunks: list[str] = []
    current: list[str] = []
    current_title = "Resume"

    def flush() -> None:
        if current:
            chunk = "\n".join(current).strip()
            if chunk:
                chunks.append(f"{current_title}\n{chunk}")

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        heading = re.match(r"^([A-Za-z][A-Za-z &/\-]{2,})\s*:?\s*$", stripped)
        match = SECTION_PATTERN.search(stripped)
        if match:
            flush()
            current_title = match.group(1).title()
            current = []
            continue

        if heading and len(stripped.split()) <= 3:
            flush()
            current_title = stripped.title()
            current = []
            continue

        current.append(line)

    flush()
    return chunks or [text]


GROQ_EMBEDDING_BASE_URL = "https://api.groq.com/openai/v1"


def _resolve_embedding_provider() -> tuple[str, str | None, str | None, str]:
    """Resolve whether embeddings should flow through OpenAI or Groq.

    GROQ is compatible with the OpenAI Python SDK, so the same API surface can
    be used against Groq's OpenAI-compatible `/v1` host. The local sentence-
    transformer fallback remains as the last-resort path.
    """
    provider = (os.getenv("EMBEDDING_PROVIDER") or "auto").lower()
    groq_key = os.getenv("GROQ_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if provider == "groq" and groq_key:
        return "groq", groq_key, GROQ_EMBEDDING_BASE_URL, os.getenv("GROQ_EMBEDDING_MODEL", "text-embedding-3-small")

    if provider == "openai" and openai_key:
        return "openai", openai_key, None, os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    if groq_key:
        return "groq", groq_key, GROQ_EMBEDDING_BASE_URL, os.getenv("GROQ_EMBEDDING_MODEL", "text-embedding-3-small")

    if openai_key:
        return "openai", openai_key, None, os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    return "local", None, None, ""


def _call_openai_compatible_embedding(text: str, api_key: str, base_url: str | None, model: str) -> list[float]:
    """Call OpenAI-compatible embedding endpoints using the OpenAI SDK.

    If the configured provider cannot be reached or returns a transport-level
    error, the pipeline falls back to the deterministic local embedding vector
    so indexing and retrieval stay operational in offline or restricted
    execution environments.
    """
    if OpenAI is None:
        return get_local_embedding(text)

    client_kwargs = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url

    try:
        client = OpenAI(**client_kwargs)
        response = client.embeddings.create(
            model=model,
            input=text,
        )
        return response.data[0].embedding
    except Exception:
        return get_local_embedding(text)


def get_openai_embedding(text: str) -> list[float]:
    """Generate embedding through OpenAI/Groq if credentials are configured."""
    provider, api_key, base_url, model = _resolve_embedding_provider()

    if provider == "groq" and api_key:
        return _call_openai_compatible_embedding(text, api_key, base_url, model)

    if provider == "openai" and api_key:
        return _call_openai_compatible_embedding(text, api_key, base_url, model)

    return get_local_embedding(text)

_LOCAL_MODEL = None


def get_local_embedding(text: str) -> list[float]:
    """Fallback embedding using sentence-transformers if available."""
    global _LOCAL_MODEL

    if SentenceTransformer is None:
        return [0.0] * 384

    if _LOCAL_MODEL is None:
        print("[embedding] Loading all-MiniLM-L6-v2...")
        _LOCAL_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        print("[embedding] Model loaded.")

    vector = _LOCAL_MODEL.encode(text)
    return vector.astype(float).tolist()


def init_chroma_collection(collection_name: str = COLLECTION_NAME, persist_dir: str | Path | None = None) -> Any:
    """Create or reuse a ChromaDB collection."""
    if chromadb is None:
        raise ImportError("chromadb is required for vector storage")

    persist_dir = persist_dir or VECTOR_DB_DIR
    client = chromadb.PersistentClient(path=str(persist_dir))
    try:
        return client.get_collection(name=collection_name)
    except Exception:
        return client.create_collection(name=collection_name)


def _to_chroma_scalar(value: Any) -> str | int | float | bool:
    """Coerce a metadata value into a type ChromaDB accepts.

    ChromaDB metadata values must be str, int, float, or bool. Fields like
    `skills` are produced as lists upstream, so they are serialized into a
    comma-separated string here. Anything else that isn't already a scalar
    is stringified as a safety net.
    """
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def build_resume_rag(resume_dir: str = "resumes", persist_dir: str | Path | None = None) -> dict[str, Any]:
    """Build a Chroma vector collection for all resumes in the supplied directory."""
    resume_root = Path(resume_dir)
    if not resume_root.exists():
        resume_root = RESUME_DIR

    # Reuse the same file parser layer from milestone 1.
    results = list_files(str(resume_root), extension=None)
    if results:
        resume_files = [result["path"] for result in results]
    else:
        resume_files = []

    collection = init_chroma_collection(persist_dir=persist_dir)

    documents = []
    metadatas = []
    ids = []

    for resume_path in resume_files:
        resume_result = read_file(resume_path)
        if not resume_result.get("success"):
            print(f"[build_resume_rag] skipped unreadable file: {resume_path} -> {resume_result.get('error')}")
            continue

        text = resume_result.get("content") or ""
        if not text.strip():
            print(f"[build_resume_rag] skipped empty extraction: {resume_path}")
            continue

        chunks = section_based_chunk(text)
        if not chunks:
            print(f"[build_resume_rag] no chunks produced for: {resume_path}")
            continue

        metadata = extract_metadata(text, resume_path)
        candidate_name = metadata.get("candidate_name") or Path(resume_path).stem

        # IMPORTANT: ChromaDB metadata values must be scalars (str/int/float/bool).
        # `skills` is a list[str] from extract_metadata(), so it must be
        # serialized here or collection.add() raises a ValueError and the
        # whole index build silently fails before any documents are stored.
        normalized_metadata = {
            key: _to_chroma_scalar(value)
            for key, value in metadata.items()
            if value is not None and not (isinstance(value, list) and len(value) == 0)
        }

        for idx, chunk in enumerate(chunks):
            documents.append(chunk)
            metadatas.append(
                {
                    **normalized_metadata,
                    "section": f"chunk_{idx + 1}",
                    "resume_file": resume_path,
                    "source": str(Path(resume_path)),
                    "candidate_name": candidate_name,
                }
            )
            ids.append(f"{Path(resume_path).stem}-{idx + 1}")

    print(f"[build_resume_rag] discovered={len(resume_files)} files; chunks={len(documents)}")

    if documents:
        print(f"[embedding] Generating embeddings for {len(documents)} chunks...")

        embeddings = []

        for i, doc in enumerate(documents, start=1):
            print(f"[embedding] {i}/{len(documents)}")
            embeddings.append(get_openai_embedding(doc))

        print("[embedding] Embeddings generated.")
        print("[chroma] Adding documents...")

        collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )

        print(f"[chroma] Collection count: {collection.count()}")

    return {
        "success": True,
        "document_count": len(documents),
        "collection_name": COLLECTION_NAME,
        "resume_files": resume_files,
    }


if __name__ == "__main__":
    result = build_resume_rag(resume_dir=str(RESUME_DIR))
    print(json.dumps(result, indent=2))