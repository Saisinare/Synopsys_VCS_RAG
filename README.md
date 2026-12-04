# Synopsys VCS RAG

Offline, local RAG system on VCS docs: ask anything about the EDA simulation tools it is pointed at (Synopsys VCS, Verilator). Nothing leaves your machine.

## Architecture

<img src="assets/architecture.svg" alt="Architecture: VCS docs → chunking → embedding/vector index and BM25 index; question → multi-query → hybrid search with RRF → local LLM → answer with citations" width="100%">

## Setup

```powershell
# Prerequisites: Python 3.10+, Git, Ollama (https://ollama.com) running locally
git clone https://github.com/Saisinare/Synopsys_VCS_RAG.git; cd Synopsys_VCS_RAG;   # get the code
ollama pull qwen3.5:4b; ollama pull qwen3-embedding:0.6b;                            # answer model + embedding model
python -m venv .venv; .\.venv\Scripts\python.exe -m pip install -r requirements.txt; # isolated Python env + dependencies
Copy-Item .env.example .env;                                                         # settings; default = bundled Verilator manual
# For VCS: copy your licensed manuals into docs/, then set VCS_DOCS_DIR=./docs and TOOL_NAME=Synopsys VCS in .env
.\.venv\Scripts\python.exe rag.py                                                    # ask questions (add --show-chunks "question" to see retrieved sources)
```

## Test results

Retrieval hit@5 on the Verilator manual (770 chunks):

| Embedding model | 18 natural-language questions |
|---|---|
| **qwen3-embedding:0.6b** (default) | **14/18** |
| nomic-embed-text | 13/18 |

---
Not affiliated with Synopsys. VCS manuals are not included; `docs/` is git-ignored. Bundled `docs_verilator/` is from [verilator/verilator](https://github.com/verilator/verilator) (LGPL-3.0 / Artistic-2.0).
