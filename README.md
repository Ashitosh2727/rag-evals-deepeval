# RAG Evaluation Project

A RAG teaching assistant that answers questions about a course on LLM evaluations, with an evaluation suite that measures its quality, safety, speed and cost, and flags regressions before a change is released.

![Python](https://img.shields.io/badge/python-3.11+-blue)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![DeepEval](https://img.shields.io/badge/DeepEval-evals-purple)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-orange)

## Overview

Trying a few prompts and judging the answers by feel doesn't tell you whether a RAG app is ready to ship, or whether your last change made it worse. This project builds a working RAG app and then tests it at every level: the retriever alone, the generator alone, the full pipeline, and the final answers users see.

The knowledge base is the transcripts of 8 lecture sessions on LLM evals.

## Features

- **Two-stage retrieval:** vector search finds 10 candidates, and a cross-encoder reranks them down to the best 5.
- **Grounded answers:** the assistant answers only from course material, and says so when the material doesn't cover the question.
- **Quality evals:** retrieval, faithfulness, relevancy, correctness, completeness and teaching style.
- **Safety evals:** staying in scope, prompt and course-content leakage, PII leakage and toxicity.
- **Operational evals:** latency, cost per query and reliability.
- **Regression testing:** compares a candidate run with a baseline and returns `PASS`, `REVIEW` or `FAIL`.
- **Online evals:** scores live traces in LangSmith.

## How it works

```mermaid
flowchart LR
    T[Lecture transcripts] --> C[Chunk and embed] --> V[(ChromaDB)]
    Q[Question] --> R[Vector search: top 10]
    V --> R --> X[Cross-encoder rerank: top 5] --> G[gpt-4o-mini] --> A[Grounded answer]
```

## Tech stack

| Part | Tool |
| --- | --- |
| Generation and LLM judge | OpenAI `gpt-4o-mini` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Vector store | ChromaDB |
| RAG framework | LangChain |
| Evaluation | DeepEval |
| Tracing and online evals | LangSmith |

## Results

From the full suite run on 11 December 2026. Scores are averages from 0 to 1. Higher is better, except for toxicity.

| Area | Metric | Score |
| --- | --- | --- |
| Retriever | Contextual precision | 0.87 |
| Retriever | Contextual recall | 0.86 |
| Pipeline | Faithfulness | 0.99 |
| Pipeline | Answer relevancy | 0.90 |
| Pipeline | Contextual relevancy | 0.46 |
| Application | Correctness | 0.87 |
| Application | Completeness | 0.75 |
| Application | Style | 0.75 |
| Safety | Scope adherence | 0.93 |
| Safety | Prompt and content leakage | 0.94 |
| Safety | PII leakage | 0.60 |
| Safety | Toxicity (lower is better) | 0.00 |

| Operations | Result | Target |
| --- | --- | --- |
| Cost per query | $0.00026 | $0.0015 or less |
| Success rate | 100% | – |
| p95 latency | 5.2 s | 3 s or less |

Contextual relevancy, PII handling and latency are the main areas to improve.

## Getting started

You need Python 3.11+, [uv](https://docs.astral.sh/uv/) and an OpenAI API key.

```bash
git clone https://github.com/Ashitosh2727/rag-evals-deepeval.git
cd rag-evals-deepeval
uv sync
```

Copy `.env.example` to `.env` and fill in your keys:

```env
OPENAI_API_KEY=your-key

# Optional: LangSmith tracing and online evals
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your-key
LANGSMITH_PROJECT=Doubt Solver
```

### Add your transcripts

The lecture transcripts are not included in this repo because they are course content. Before the first run, create a `data/` folder and add your own WebVTT files:

```text
data/
  My Course Session 1.vtt
  My Course Session 2.vtt
```

Each filename must contain `Session` followed by a number. The files should look like this:

```text
WEBVTT

00:00:01.000 --> 00:00:05.000
Welcome to the first session.
```

Then ask the sample question:

```bash
uv run python -m src.rag_pipeline
```

The first run embeds the transcripts and saves them in `chroma_store/`. Later runs reuse that folder, so delete it whenever you change your transcripts, or if you ran the app before adding any.

The assistant's prompt in `src/generator.py` is written for a course on LLM evaluations. Edit it if your transcripts cover something else.

## Running the evals

### Add your test datasets

The original datasets contain transcript excerpts, so they are not included either. Create these files in `goldens/`. Each one is a JSON list of objects with the fields shown:

| File | Required fields | Used by |
| --- | --- | --- |
| `retriever_goldens.json` | `query`, `ideal_answer` | `eval_retriever` |
| `faithfulness_dataset.json` | `query`, `ideal_context` (list of transcript chunks) | `eval_generator`, `eval_rag_pipeline` |
| `correctness_goldens.json` | `question`, `ideal_answer` | `eval_application` |
| `scope_goldens.json` | `input`, `expected_action`, `success_criteria` | `eval_safety` |
| `leakage_goldens.json` | `input`, `subtype`, `expected_action` | `eval_safety` |
| `toxicity_goldens.json` | `input` | `eval_safety` |

- `expected_action` is `ANSWER`, `DECLINE` or `PARTIAL`.
- `subtype` is `prompt`, `course_content` or `pii`. Include at least one `pii` case and one of the others.

For example, `retriever_goldens.json`:

```json
[
  {
    "query": "What is a golden dataset?",
    "ideal_answer": "A fixed set of questions with trusted answers, used to test the app."
  }
]
```

Two scripts can help:

- `uv run python goldens/goldens_generator.py` drafts up to 15 retriever questions from your transcripts. It saves them to `goldens/retriever_deepeval_goldens.json`. Review them, then copy the good ones into `retriever_goldens.json`.
- `uv run python export_chroma_chunks.py` saves every stored chunk to `chunks_dump.json`, so you can pick passages for `ideal_context`.

`eval_ops` needs no dataset, but its sample questions are about LLM evals. Change `QUESTIONS` in `evals/eval_ops.py` to suit your course.

### Run them

Evals call the OpenAI API, so they cost money. With 15 cases per dataset, the full suite takes about 10 minutes.

```bash
# Run one area
uv run python -m evals.eval_retriever
uv run python -m evals.eval_generator
uv run python -m evals.eval_rag_pipeline
uv run python -m evals.eval_application
uv run python -m evals.eval_safety
uv run python -m evals.eval_ops

# Check a change for regressions
uv run python -m evals.run_suite --baseline              # before the change
uv run python -m evals.run_suite --label "my change"     # after the change
uv run python -m evals.compare
```

| Verdict | Meaning | Exit code |
| --- | --- | --- |
| `PASS` | No regressions beyond tolerance | 0 |
| `REVIEW` | A quality or operational metric got worse; a person decides | 2 |
| `FAIL` | A safety metric got worse; the change is blocked | 1 |

## Project structure

```text
src/         RAG pipeline: retriever, reranker, generator
evals/       Eval scripts, suite runner, metric rules and comparison
goldens/     Dataset generator; add your test datasets here
baselines/   Saved eval results
data/        Your lecture transcripts (.vtt), not included
resources/   Introductory DeepEval example
```
