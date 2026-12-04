"""Compare embedding models on the Verilator docs: is the needed section in the top 5?

Run:  $env:VCS_DOCS_DIR = ".\\docs_verilator"; $env:TOOL_NAME = "Verilator"
      python eval_embeddings.py nomic-embed-text qwen3-embedding:0.6b

Most questions are phrased the way a user would ask, without the exact option name,
so they test meaning (embeddings) rather than keyword matching.
"""
import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

CASES = [
    ("How do I turn on code coverage collection?", ["option --coverage"]),
    ("How do I dump waveforms to an FST file?", ["FST", "--trace-fst"]),
    ("What does the WIDTHTRUNC warning mean?", ["option WIDTHTRUNC"]),
    ("How do I stop Verilator printing a particular warning?", ["option -Wno-<message>", "Disabling Warnings"]),
    ("How do I run the simulation on several CPU cores?", ["Multithreading", "option --threads"]),
    ("How do I make uninitialised X values random instead of zero?", ["--x-assign", "--x-initial"]),
    ("How do I choose which module is the top of the design?", ["--top-module"]),
    ("How can I only check my code for errors without generating C++?", ["option --lint-only"]),
    ("How do I build a runnable simulation executable in one command?", ["option --binary", "option --build"]),
    ("How do I enable support for delays like #10 and event controls?", ["option --timing"]),
    ("What does the UNOPTFLAT warning mean?", ["option UNOPTFLAT"]),
    ("Which warning is reported when a signal is driven from more than one always block?", ["option MULTIDRIVEN"]),
    ("How do I set the random seed when running the simulation?", ["+verilator+seed"]),
    ("How can I save the simulation state and restore it later?", ["option --savable", "Save/Restore"]),
    ("How do I call C functions from my SystemVerilog code?", ["(DPI)"]),
    ("How do I turn off a warning for just a few lines of code?", ["lint_off", "Disabling Warnings"]),  # that section shows the lint_off/lint_on pair
    ("How do I connect a Verilated model to SystemC?", ["Connecting to SystemC"]),
    ("How do I find out which parts of my model are slow?", ["option --prof-", "Profiling"]),
]


def score(rag, retriever_factory):
    hits, misses = 0, []
    for question, needles in CASES:
        found = [d["location"] for d, _ in retriever_factory(question)]
        if any(n in loc for loc in found for n in needles):
            hits += 1
        else:
            misses.append(question)
    return hits, misses


def main(models):
    rows = []
    for model in models:
        os.environ["EMBED_MODEL"] = model
        os.environ["EXPAND"] = "0"
        rag = importlib.reload(importlib.import_module("rag"))
        docs = rag.load_chunks()
        vec, bm25, heads = rag.VectorIndex(), rag.BM25Index(), rag.BM25Index(field="location")
        for index in (vec, bm25, heads):
            index.add_documents(docs)
        hybrid = rag.Retriever(vec, bm25, heads)
        v, v_miss = score(rag, lambda q: vec.search(q, 5))
        h, h_miss = score(rag, lambda q: hybrid.search(q, 5))
        rag.EXPAND = True
        f, f_miss = score(rag, lambda q: rag.retrieve(q, hybrid))
        rows.append((model, v, h, f, f_miss))

    n = len(CASES)
    print(f"\n{'model':24s} {'vector only':>12s} {'hybrid':>8s} {'+multi-query':>13s}   (top 5, {n} questions)")
    for model, v, h, f, f_miss in rows:
        print(f"{model:24s} {v:>9d}/{n} {h:>5d}/{n} {f:>10d}/{n}")
        for q in f_miss:
            print(f"    missed with multi-query: {q}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["nomic-embed-text", "qwen3-embedding:0.6b"])
