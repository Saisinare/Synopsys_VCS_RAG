# Synopsys VCS RAG

Offline, local RAG system on VCS docs: ask anything about the EDA simulation tools it is pointed at (Synopsys VCS, Verilator). Nothing leaves your machine.

## Architecture

<img src="assets/architecture.svg" alt="Architecture: VCS docs → chunking → embedding/vector index and BM25 index; question → multi-query → hybrid search with RRF → local LLM → answer with citations" width="100%">

## Setup

```powershell
                                                                                # 0 ▸ Prerequisites Python 3.10+ · Git · Ollama

git clone https://github.com/Saisinare/Synopsys_VCS_RAG.git                     # 1 ▸ Get the code  clone
cd Synopsys_VCS_RAG                                                             #                   enter folder

ollama pull qwen3.5:4b                                                          # 2 ▸ Local models  answer LLM
ollama pull qwen3-embedding:0.6b                                                #                   embedder

python -m venv .venv                                                            # 3 ▸ Python env    virtualenv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt                   #                   dependencies

Copy-Item .env.example .env                                                     # 4 ▸ Configure     default: Verilator docs
                                                                                #     VCS → licensed manuals in docs/, then in .env:
                                                                                #           VCS_DOCS_DIR=./docs  TOOL_NAME=Synopsys VCS

.\.venv\Scripts\python.exe rag.py                                               # 5 ▸ Ask           interactive
.\.venv\Scripts\python.exe rag.py --show-chunks "How do I dump FST waveforms?"  #                   one question + sources
```

## Test results

Retrieval hit@5 on the Verilator manual (770 chunks):

| Embedding model | 18 natural-language questions |
|---|---|
| **qwen3-embedding:0.6b** (default) | **14/18** |
| nomic-embed-text | 13/18 |

---
Not affiliated with Synopsys. VCS manuals are not included; `docs/` is git-ignored. Bundled `docs_verilator/` is from [verilator/verilator](https://github.com/verilator/verilator) (LGPL-3.0 / Artistic-2.0).
