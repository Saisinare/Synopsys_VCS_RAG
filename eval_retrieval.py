r"""Run with: $env:VCS_DOCS_DIR=".\docs_verilator"; $env:TOOL_NAME="Verilator"; python eval_retrieval.py

Retrieval ablation for vcs_rag on the Verilator docs: is the needed chunk in the final top 5?"""
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import rag  # noqa: E402

CASES = [
    ("How do I enable code coverage and view the report?",
     [lambda d: d["location"].endswith("option --coverage"), lambda d: "verilator_coverage" in d["source"]]),
    ("How do I dump waveforms to an FST file?",
     [lambda d: "FST" in d["location"] or "--trace-fst" in d["location"]]),
    ("What does the WIDTHTRUNC warning mean and how do I suppress it?",
     [lambda d: d["location"].endswith("option WIDTHTRUNC"),
      lambda d: "option -Wno-" in d["location"] or "lint_off" in d["location"]]),
    ("What is the maximum number of threads Verilator can use for simulation?",
     [lambda d: "Multithreading" in d["location"] or "option --threads" in d["location"]]),
]

docs = rag.load_chunks()
vec, bm25, heads = rag.VectorIndex(), rag.BM25Index(), rag.BM25Index(field="location")
for index in (vec, bm25, heads):
    index.add_documents(docs)

configs = [
    ("baseline (vector+bm25)", (vec, bm25), False, False),
    ("+ headings index", (vec, bm25, heads), False, False),
    ("+ multi-query", (vec, bm25, heads), True, False),
    ("+ rerank (full)", (vec, bm25, heads), True, True),
]
for name, indexes, expand, rr in configs:
    rag.EXPAND, rag.RERANK = expand, rr
    r = rag.Retriever(*indexes)
    total = 0
    marks = []
    for q, needs in CASES:
        hits = [d for d, _ in rag.retrieve(q, r)]
        got = sum(any(n(d) for d in hits) for n in needs)
        total += got
        marks.append(f"{got}/{len(needs)}")
    print(f"{name:26s} {'  '.join(marks)}   total {total}/6")

