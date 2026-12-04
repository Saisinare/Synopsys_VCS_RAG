# Synopsys VCS RAG

Offline, local RAG system on VCS docs: ask anything about the EDA simulation tools it is pointed at (Synopsys VCS, Verilator). Nothing leaves your machine.

## Architecture

<img src="assets/architecture.svg" alt="Architecture: VCS docs → chunking → embedding/vector index and BM25 index; question → multi-query → hybrid search with RRF → local LLM → answer with citations" width="100%">

## Setup

```powershell
# Prerequisites: Python 3.10+, Git, Ollama

# 1. Get the code
git clone https://github.com/Saisinare/Synopsys_VCS_RAG.git
cd Synopsys_VCS_RAG

# 2. Local models
ollama pull qwen3.5:4b
ollama pull qwen3-embedding:0.6b

# 3. Python env
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 4. Configure (default: Verilator docs)
Copy-Item .env.example .env
# For VCS: put licensed manuals in docs/ and set
# VCS_DOCS_DIR=./docs, TOOL_NAME=Synopsys VCS in .env

# 5. Ask
.\.venv\Scripts\python.exe rag.py                                               # interactive
.\.venv\Scripts\python.exe rag.py --show-chunks "How do I dump FST waveforms?"  # show sources
```

## Test results

Verilator manual (770 chunks), 18 natural-language questions + 3 unanswerable, `python eval_rag.py`:

| Layer | Metric | Result |
|---|---|---|
| Retrieval | hit@5 · MRR · precision@5 | **18/18** · 0.93 · 0.36 |
| Generation | faithfulness · relevance (LLM judge, 1–5) | **4.8** · 5.0 |
| | refusal on unanswerable questions | **3/3** |
| System | latency p50 · p95 (RTX 4050, 6 GB) | 18.6 s · 24.0 s |
| | tokens per question | ~1.4k |

Query-rewrite prompt fix (section/feature name first, option names only when sure): hit@5 14 → 18, MRR 0.63 → 0.93.

Embedder comparison (hit@5, `python eval_embeddings.py`): **qwen3-embedding:0.6b 14/18** · nomic-embed-text 13/18.

---
Not affiliated with Synopsys. VCS manuals are not included; `docs/` is git-ignored. Bundled `docs_verilator/` is from [verilator/verilator](https://github.com/verilator/verilator) (LGPL-3.0 / Artistic-2.0).
