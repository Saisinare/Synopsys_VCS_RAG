"""End-to-end RAG evaluation: retrieval, generation and system metrics in one run.

Run:  python eval_rag.py            (uses .env: docs, models, EXPAND)

Retrieval  hit@5, MRR, precision@5   chunk relevance = location matches a needle from CASES
Generation faithfulness, relevance   1-5, scored by the local LLM as a judge (temperature 0)
           refusal                   unanswerable questions must say "not covered"
System     latency p50/p95, tokens per question

The judge is the same small local model that writes the answers, so treat its scores as a
rough signal, not ground truth.
"""
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import rag
from eval_embeddings import CASES

UNANSWERABLE = [
    "What is the price of a commercial Verilator enterprise license?",
    "How do I check out a Verilator license from a FlexLM license server?",
    "How do I open a Verilator waveform in Cadence SimVision's SHM database format?",
]

JUDGE_FAITHFUL = """You are grading an answer produced by a documentation assistant.

<context>
{context}
</context>

<answer>
{answer}
</answer>

Is every factual claim in the answer (options, commands, behaviour) supported by the context?
5 = everything supported, 3 = mostly supported with a small unsupported detail,
1 = main claims are not in the context or contradict it.
Reply with only the number."""

JUDGE_RELEVANT = """Question: {question}

Answer:
{answer}

Does the answer directly address the question? 5 = fully answers it, 3 = partly,
1 = off topic or no real answer. Reply with only the number."""

JUDGE_REFUSAL = """Question: {question}

Answer:
{answer}

Did the assistant say that this is not covered by the documentation (instead of giving a
concrete answer)? Reply with only YES or NO."""


def judge_score(prompt):
    reply = rag.llm_text(prompt, 10, temperature=0)
    m = re.search(r"[1-5]", reply)
    return int(m.group()) if m else None


def generate(question, hits):
    """Same as rag.answer, but keeps the timing and token usage."""
    context = "\n\n---\n\n".join(doc["content"] for doc, _ in hits)
    t = time.perf_counter()
    msg = rag.client.messages.create(
        model=rag.CHAT_MODEL,
        max_tokens=1500,
        system=rag.SYSTEM,
        messages=[{"role": "user", "content": f"<context>\n{context}\n</context>\n\nQuestion: {question}"}],
        thinking={"type": "disabled"},
    )
    seconds = time.perf_counter() - t
    text = "".join(b.text for b in msg.content or [] if b.type == "text").strip()
    tokens = (msg.usage.input_tokens or 0) + (msg.usage.output_tokens or 0)
    return text, context, seconds, tokens


def pct(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, round(p / 100 * (len(values) - 1)))]


def main():
    retriever = rag.build_retriever()
    rows, refusals, retr_t, gen_t, tokens = [], [], [], [], []

    for i, (question, needles) in enumerate(CASES, 1):
        t = time.perf_counter()
        hits = rag.retrieve(question, retriever)
        retr_t.append(time.perf_counter() - t)

        relevant = [any(n in doc["location"] for n in needles) for doc, _ in hits]
        rank = relevant.index(True) + 1 if True in relevant else None

        text, context, seconds, tok = generate(question, hits)
        gen_t.append(seconds)
        tokens.append(tok)
        faithful = judge_score(JUDGE_FAITHFUL.format(context=context, answer=text))
        relevance = judge_score(JUDGE_RELEVANT.format(question=question, answer=text))
        rows.append((question, rank, sum(relevant) / len(hits), faithful, relevance))
        print(f"[{i:2d}/{len(CASES)}] rank={rank or '-'} faithful={faithful} relevant={relevance}  {question}")

    for question in UNANSWERABLE:
        hits = rag.retrieve(question, retriever)
        text, *_ = generate(question, hits)
        said_no = rag.llm_text(JUDGE_REFUSAL.format(question=question, answer=text), 5, temperature=0)
        refusals.append("YES" in said_no.upper())
        print(f"[unanswerable] refused={refusals[-1]}  {question}")

    n = len(rows)
    hit = sum(r[1] is not None for r in rows)
    mrr = sum(1 / r[1] for r in rows if r[1]) / n
    prec = statistics.mean(r[2] for r in rows)
    faith = statistics.mean(r[3] for r in rows if r[3])
    relev = statistics.mean(r[4] for r in rows if r[4])
    total = [a + b for a, b in zip(retr_t, gen_t)]

    print(f"\n=== {rag.TOOL_NAME} docs · embed {rag.EMBED_MODEL} · LLM {rag.CHAT_MODEL} · multi-query {rag.EXPAND} ===")
    print("Retrieval")
    print(f"  hit@5          {hit}/{n} ({hit / n:.0%})")
    print(f"  MRR            {mrr:.2f}")
    print(f"  precision@5    {prec:.2f}")
    print("Generation (local LLM judge, 1-5)")
    print(f"  faithfulness   {faith:.1f}")
    print(f"  relevance      {relev:.1f}")
    print(f"  refusal        {sum(refusals)}/{len(refusals)} unanswerable questions declined")
    print("System")
    print(f"  retrieval      p50 {pct(retr_t, 50):.1f}s   p95 {pct(retr_t, 95):.1f}s")
    print(f"  total          p50 {pct(total, 50):.1f}s   p95 {pct(total, 95):.1f}s")
    print(f"  tokens/query   {statistics.mean(tokens):.0f}")


if __name__ == "__main__":
    main()
