# Synopsys VCS RAG

A local, private RAG (retrieval-augmented generation) assistant for **Verilog/SystemVerilog simulator documentation**. It's built for the Synopsys VCS manuals and also runs on any simulator's docs. Everything runs on your machine through [Ollama](https://ollama.com): the documents, embeddings and answers never leave it.

> Not affiliated with or endorsed by Synopsys. VCS manuals are proprietary and are **not** included. You bring your own licensed copy. The repository ships with the open-source **Verilator** manual so you can try it straight away.

## How it works

```
docs (PDF / HTML / RST / MD / TXT)
  → page- and heading-aware chunks (each CLI option and warning is its own chunk)
  → vector index (qwen3-embedding) + BM25 (keeps options like -debug_access+all whole) + headings BM25
  → multi-query expansion (the LLM writes 3 extra searches in the manual's wording)
  → Reciprocal Rank Fusion → top 5 chunks
  → local Qwen answers ONLY from those chunks, citing file + page/section
```

## Setup (Windows PowerShell)

1. Install [Ollama](https://ollama.com) and pull the models:
   ```powershell
   ollama pull qwen3.5:4b
   ollama pull qwen3-embedding:0.6b
   ```
   Optional, for better answers on a GPU with 6 GB or more: `ollama pull qwen3:8b`, then set `CHAT_MODEL=qwen3:8b`.

2. Create the environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   Copy-Item .env.example .env
   ```
   On macOS or Linux use `python3 -m venv .venv`, `.venv/bin/pip install -r requirements.txt` and `cp .env.example .env`.

3. Ask questions:
   ```powershell
   .\.venv\Scripts\python.exe rag.py                      # interactive
   .\.venv\Scripts\python.exe rag.py --show-chunks "How do I dump waveforms to an FST file?"
   ```
   The first run embeds every chunk, which takes a few minutes for a large manual. The vectors are then cached in `embeddings_cache_*.json`.

## Using your VCS manuals

Put the PDFs or HTML from SolvNetPlus or `$VCS_HOME/doc` in `docs/`, then set in `.env`:

```
VCS_DOCS_DIR=./docs
TOOL_NAME=Synopsys VCS
```

`.gitignore` keeps everything in `docs/` and the embedding caches out of git, so licensed content is never committed.

| Format | Chunking | Citation |
|---|---|---|
| `.pdf` | per page, ~1800 characters | file + page |
| `.html` | per h1–h4 heading | file + heading |
| `.rst` (Sphinx) | per heading and per `.. option::` | file + heading path |
| `.md` / `.txt` | per `#` heading | file + heading |

## Settings (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `CHAT_MODEL` | `qwen3.5:4b` | answer model (Anthropic-compatible API) |
| `EMBED_MODEL` | `qwen3-embedding:0.6b` | embedding model (`nomic-embed-text` also supported) |
| `VCS_DOCS_DIR` | `docs` | folder to index |
| `TOOL_NAME` | `Synopsys VCS` | tool name used in the prompts |
| `EXPAND` | `1` | multi-query expansion |
| `RERANK` | `0` | LLM rerank of a 15-chunk pool |

## Evaluation (Verilator manual, top-5 retrieval)

`eval_retrieval.py`: 4 questions, 6 required chunks, with `qwen3-embedding:0.6b`:

| Setup | Score |
|---|---|
| vector + BM25 | 4/6 |
| + headings index | 4/6 |
| **+ multi-query** (default) | **5/6** |
| + LLM rerank | 5/6 |

`eval_embeddings.py`: 18 questions phrased without exact option names:

| Embedding model | Vector only | Hybrid | + multi-query |
|---|---|---|---|
| nomic-embed-text | 13/18 | 12/18 | 13/18 |
| **qwen3-embedding:0.6b** | **14/18** | 12/18 | **14/18** |

Known gaps: the "how to suppress a warning" part of two-part questions (with qwen3-embedding), save/restore, DPI, `lint_off` comments and profiling. The answer model is a 4B model and can still occasionally invent an option when the right chunk isn't retrieved. Check `--show-chunks`.

Run them with `VCS_DOCS_DIR=./docs_verilator` and `TOOL_NAME=Verilator`.

## Included documentation

`docs_verilator/` contains 20 pages of the Verilator user guide from [verilator/verilator](https://github.com/verilator/verilator) (`docs/guide`), © Wilson Snyder, licensed LGPL-3.0-only OR Artistic-2.0. Code examples in it are CC0.
