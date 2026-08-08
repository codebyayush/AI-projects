from __future__ import annotations

import json
import time
from pathlib import Path
from statistics import mean

from job_matcher import match_job
from resume_rag import build_resume_rag

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
REPORT_DIR = BASE_DIR / "reports"


def evaluate() -> dict:
    """Run end-to-end retrieval experiments and capture metrics."""
    job_file = DATASET_DIR / "job_descriptions.json"
    jobs_payload = json.loads(job_file.read_text(encoding="utf-8"))
    jobs = jobs_payload.get("jobs", [])

    build_result = build_resume_rag(resume_dir=str(BASE_DIR / "resumes"))
    if not build_result.get("success", False):
        raise RuntimeError("The RAG index build failed")

    run_rows = []
    recalls = []
    latencies = []

    top_k = 10

    for job in jobs:
        job_id = job.get("job_id")
        target_candidates = set(job.get("target_candidates") or [])
        description = job.get("description") or ""

        start = time.perf_counter()
        result = match_job(description, top_k=top_k)
        latency = time.perf_counter() - start

        top_matches = result.get("top_matches", [])
        matched_names = {entry.get("candidate_name") or "" for entry in top_matches}
        matched_lookup = {entry.get("candidate_name") or "" for entry in top_matches}
        hit_count = len(target_candidates & matched_lookup)
        recall = hit_count / max(len(target_candidates), 1)

        run_rows.append(
            {
                "job_id": job_id,
                "title": job.get("title"),
                "target_candidates": sorted(target_candidates),
                "retrieved_candidates": sorted(matched_names),
                "recall_at_10": recall,
                "latency_seconds": latency,
            }
        )

        recalls.append(recall)
        latencies.append(latency)

    report = {
        "dataset": {
            "resume_count": len(list((BASE_DIR / "resumes").glob("*.txt"))) + len(list((BASE_DIR / "resumes").glob("*.pdf"))) + len(list((BASE_DIR / "resumes").glob("*.docx"))),
            "job_count": len(jobs),
            "index_document_count": build_result.get("document_count", 0),
            "top_k": top_k,
        },
        "retrieval_accuracy": {
            "recall_at_10_mean": mean(recalls) if recalls else 0.0,
            "recall_at_10_by_job": run_rows,
        },
        "latency": {
            "seconds_mean": mean(latencies) if latencies else 0.0,
            "seconds_by_job": [{"job_id": row["job_id"], "title": row["title"], "latency_seconds": row["latency_seconds"]} for row in run_rows],
        },
        "jobs": run_rows,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "retrieval_evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = evaluate()
    print(json.dumps(result, indent=2))
