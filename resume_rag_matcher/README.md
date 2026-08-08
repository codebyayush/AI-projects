# Resume RAG Matcher

This project implements a lightweight resume-to-job retrieval pipeline with a Chroma vector store, keyword-aware scoring, and a Groq/OpenAI-compatible embedding abstraction.

## Project shape

- `resume_rag.py` builds the resume index and extracts resume metadata.
- `job_matcher.py` performs hybrid semantic + keyword retrieval and returns top-ranked candidates.
- `evaluation.py` produces benchmark metrics for retrieval accuracy and end-to-end latency.
- `dataset/job_descriptions.json` contains 6 benchmark job descriptions and target candidate mappings.
- `notebooks/resume_rag_experiments.ipynb` is the notebook scaffold for experiments and analysis.

## Environment

Set a Groq API key if you want external embeddings:

```powershell
$env:GROQ_API_KEY="your-groq-key"
$env:EMBEDDING_PROVIDER="groq"
```

If no external key is available, the pipeline uses the local SentenceTransformer path if installed, otherwise an inert vector placeholder.

## Local commands

```powershell
py -3.14 resume_rag.py
py -3.14 job_matcher.py
py -3.14 evaluation.py
```

## Evaluation metrics

The benchmark report captures:

- resume count
- job description count
- index document count
- recall@5 across the six benchmark jobs
- average latency across the run
