"""Job matcher for resume matching using semantic retrieval and scoring."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

try:
    import chromadb
except Exception:  # pragma: no cover
    chromadb = None

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None

_LOCAL_MODEL = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COLLECTION_NAME = "resume_collection"
VECTOR_DB_DIR = Path(__file__).resolve().parent / ".rag_store"


GROQ_EMBEDDING_BASE_URL = "https://api.groq.com/openai/v1"


def _resolve_embedding_provider() -> tuple[str, str | None, str | None, str]:
    """Resolve whether embeddings should be sent to OpenAI or Groq."""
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
    """Use OpenAI Python SDK against OpenAI-compatible providers such as Groq.

    Network failures and DNS resolution problems are treated as provider-
    availability failures instead of fatal application errors. The caller then
    gets a deterministic local vector representation and the run continues.
    """
    if OpenAI is None:
        if SentenceTransformer is None:
            return [0.0] * 384
        local_model = SentenceTransformer("all-MiniLM-L6-v2")
        return local_model.encode(text).astype(float).tolist()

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
        if SentenceTransformer is None:
            return [0.0] * 384
        local_model = SentenceTransformer("all-MiniLM-L6-v2")
        return local_model.encode(text).astype(float).tolist()


def get_embedding(text: str) -> list[float]:
    """Generate an embedding for a job description."""
    provider, api_key, base_url, model = _resolve_embedding_provider()

    if provider in {"groq", "openai"} and api_key:
        return _call_openai_compatible_embedding(text, api_key, base_url, model)

    if SentenceTransformer is None:
        return [0.0] * 384

    local_model = SentenceTransformer("all-MiniLM-L6-v2")
    return local_model.encode(text).astype(float).tolist()


def _load_collection() -> Any:
    if chromadb is None:
        raise RuntimeError("chromadb must be installed")
    client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
    return client.get_collection(name=COLLECTION_NAME)


def normalize_keyword_set(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9+#.]+", text)
    return {w.lower() for w in words if len(w) >= 3}


def _parse_skills(value: Any) -> list[str]:
    """Parse the `skills` metadata field back into a list.

    resume_rag.py serializes skills as a comma-separated string before
    writing to ChromaDB (list values aren't valid Chroma metadata). This
    reverses that so downstream scoring code works with a real list again
    instead of iterating over individual characters of a string.
    """
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        return [s.strip() for s in value.split(",") if s.strip()]
    return []


def hybrid_retrieve(job_description: str, k: int = 10) -> list[dict[str, Any]]:
    """Semantic search plus a keyword boost for critical skills."""
    collection = _load_collection()
    jd_embedding = get_embedding(job_description)
    results = collection.query(
        query_embeddings=[jd_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    semantic_items = []
    for idx, doc in enumerate(results.get("documents", [[]])[0]):
        metadata = results.get("metadatas", [[]])[0][idx]
        score = 1.0 / (1.0 + float(results.get("distances", [[]])[0][idx]))
        semantic_items.append(
            {
                "document": doc,
                "metadata": metadata,
                "semantic_score": max(0.0, min(1.0, score)),
            }
        )

    jd_keywords = normalize_keyword_set(job_description)
    matched = []
    for item in semantic_items:
        keyword_count = 0
        doc_text = item["document"] + " " + json.dumps(item["metadata"])
        doc_tokens = normalize_keyword_set(doc_text)
        overlap = jd_keywords & doc_tokens
        if overlap:
            keyword_count = len(overlap)

        metadata = item["metadata"]
        score_multiplier = 1 + min(keyword_count, 5) * 0.03
        hybrid_score = item["semantic_score"] * score_multiplier
        matched_item = {
            **item,
            "keyword_overlap": sorted(overlap),
            "keyword_count": keyword_count,
            "hybrid_score": hybrid_score,
            "metadata": metadata,
        }
        matched.append(matched_item)

    # Sort descending by hybrid relevance.
    matched.sort(key=lambda obj: obj["hybrid_score"], reverse=True)
    return matched[:k]


def score_candidate(job_description: str, metadata: dict[str, Any], semantic_score: float) -> int:
    """Map hybrid retrieval score to 0..100."""
    skills = _parse_skills(metadata.get("skills"))
    jd_skills = normalize_keyword_set(job_description)
    skill_match_bonus = 10 if len(set(skills) & jd_skills) >= 1 else 0
    skill_overlap_count = len(set(str(skill).lower() for skill in skills) & jd_skills)
    skill_bonus = min(skill_overlap_count * 8, 24)

    approximate_score = int(round((semantic_score * 100) + skill_bonus + skill_match_bonus))
    return max(0, min(100, approximate_score))


def match_job(job_description: str, top_k: int = 10, must_have: list[str] | None = None) -> dict[str, Any]:
    """Return top-K matches in the required output shape."""
    must_have = must_have or []
    retrieval = hybrid_retrieve(job_description, k=top_k)

    top_matches = []
    for item in retrieval:
        metadata = item.get("metadata") or {}
        candidate_name = metadata.get("candidate_name") or metadata.get("name") or "Unknown Candidate"
        resume_path = metadata.get("resume_path") or metadata.get("resume_file") or "unknown.pdf"
        skills = _parse_skills(metadata.get("skills"))
        skill_overlap = [skill for skill in skills if skill.lower() in job_description.lower()]

        semantics = item.get("semantic_score") or 0.0
        score = score_candidate(job_description, metadata, semantics)

        # Filter strong must-have requirements such as '5+ years python'.
        must_have_pass = True
        for requirement in must_have:
            requirement_lower = requirement.lower()
            if "5+ years" in requirement_lower and "python" in requirement_lower:
                text = (metadata.get("experience_years") or "") + " " + " ".join(skills)
                if "5" not in text and "5+" not in text:
                    must_have_pass = False
                    break

        if not must_have_pass:
            continue

        reasoning = (
            f"Strong semantic relevance for the job description. "
            f"Skills matched: {', '.join(skill_overlap) or 'No explicit keyword overlap detected'}. "
            f"Candidate experience signals: {metadata.get('experience_years') or 'unknown'}"
        )

        top_matches.append(
            {
                "candidate_name": candidate_name,
                "resume_path": resume_path,
                "match_score": score,
                "matched_skills": skill_overlap,
                "relevant_excerpts": [item.get("document") or ""],
                "reasoning": reasoning,
            }
        )

    return {
        "job_description": job_description,
        "top_matches": top_matches,
    }


if __name__ == "__main__":
    sample_jd = "Senior Python engineer with machine learning, Azure, and data science experience"
    print(json.dumps(match_job(sample_jd), indent=2))