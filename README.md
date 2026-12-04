# Synopsys VCS RAG

Offline, local RAG system on VCS docs: ask anything about the EDA simulation tools it is pointed at (Synopsys VCS, Verilator). Nothing leaves your machine.

## Architecture

```mermaid
flowchart LR
    subgraph Indexing
        D["Docs<br/>PDF · HTML · RST · MD"] --> C["Chunker<br/>page / heading / option-aware"]
        C --> E["Embedder<br/>qwen3-embedding:0.6b · 1024-d"]
        E --> V[("Vector index<br/>cosine")]
        C --> B[("BM25<br/>option-aware tokens")]
        C --> H[("BM25<br/>headings")]
    end
    subgraph Query
        Q["Question"] --> X["Multi-query expansion<br/>LLM · T=0"]
        X --> V & B & H
        V & B & H --> R["Reciprocal Rank Fusion<br/>k=60 · top-5"]
        R --> L["LLM · qwen3.5:4b<br/>Ollama · Anthropic Messages API"]
        L --> A["Answer<br/>+ file/section citations"]
    end
```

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
