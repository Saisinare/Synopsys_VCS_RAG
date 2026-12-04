"""Synopsys VCS RAG: ask questions about your VCS documentation (user guide, quick reference, release notes).

Put your VCS manuals in ./docs (PDF, HTML, Markdown or plain text). They are proprietary
Synopsys documents, so they stay on this machine: embeddings and answers run in local Ollama.

Pipeline (same as the course RAG section):
  docs -> page/heading-aware chunks -> vector index + BM25 -> RRF -> local Qwen answer

Run:
  python rag.py                       # interactive questions
  python rag.py "how do I enable full debug access?"
  python rag.py --show-chunks "..."   # also print the retrieved chunks
"""

import hashlib
import json
import math
import os
import re
import sys
import urllib.request
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

from anthropic import Anthropic

try:  # optional: read settings from a .env file next to this script (see .env.example)
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).with_name(".env"))
except ImportError:
    pass

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3.5:4b")  # set CHAT_MODEL=qwen3:8b after pulling it
EMBED_MODEL = os.getenv("EMBED_MODEL", "qwen3-embedding:0.6b")  # or nomic-embed-text
HERE = Path(__file__).parent
DOCS_DIR = Path(os.getenv("VCS_DOCS_DIR", "docs"))
if not DOCS_DIR.is_absolute():  # relative paths (e.g. from .env) are relative to this script
    DOCS_DIR = (HERE / DOCS_DIR).resolve()
# one cache per docs folder AND embedding model, so switching models doesn't throw vectors away
CACHE_FILE = HERE / f"embeddings_cache_{DOCS_DIR.name}_{re.sub(r'[^\w.-]', '_', EMBED_MODEL)}.json"
TOP_K = 5
MAX_CHARS = 1800  # target chunk size

client = Anthropic(base_url=OLLAMA_URL, api_key="ollama")


# ---------- 1. loading + chunking ----------

def split_long(text, limit=MAX_CHARS):
    """Group paragraphs into pieces of at most ~limit characters (hard-split huge paragraphs)."""
    pieces, current = [], ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        while len(para) > limit:  # e.g. a long option table extracted as one block
            pieces.append(para[:limit])
            para = para[limit:]
        if current and len(current) + len(para) > limit:
            pieces.append(current.strip())
            current = ""
        if para:
            current += para + "\n\n"
    if current.strip():
        pieces.append(current.strip())
    return pieces


def make_chunk(source, location, text, n):
    return {
        "id": f"{source}#{location}#{n}",
        "source": source,
        "location": location,
        "content": f"[{source} | {location}]\n\n{text}",
    }


def load_pdf(path):
    """One or more chunks per page, so answers can cite page numbers."""
    from pypdf import PdfReader

    chunks = []
    for page_no, page in enumerate(PdfReader(path).pages, start=1):
        text = (page.extract_text() or "").strip()
        if len(text) < 80:  # blank pages, page-number-only pages
            continue
        for n, piece in enumerate(split_long(text), start=1):
            chunks.append(make_chunk(path.name, f"page {page_no}", piece, n))
    return chunks


class _TextExtractor(HTMLParser):
    """Collect visible text from HTML, remembering the latest h1-h4 heading."""

    def __init__(self):
        super().__init__()
        self.sections, self.heading, self.buf, self.in_heading, self.skip = [], "Introduction", [], False, False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip = True
        elif tag in ("h1", "h2", "h3", "h4"):
            self._flush()
            self.in_heading, self.heading = True, ""
        elif tag in ("p", "br", "li", "tr", "pre", "div"):
            self.buf.append("\n\n" if tag in ("p", "pre", "div") else "\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip = False
        elif tag in ("h1", "h2", "h3", "h4"):
            self.in_heading = False

    def handle_data(self, data):
        if self.skip:
            return
        if self.in_heading:
            self.heading += data.strip() + " "
        else:
            self.buf.append(data)

    def _flush(self):
        text = re.sub(r"[ \t]+", " ", "".join(self.buf)).strip()
        if len(text) > 80:
            self.sections.append((self.heading.strip() or "Section", text))
        self.buf = []


def load_html(path):
    parser = _TextExtractor()
    parser.feed(path.read_text(encoding="utf-8", errors="ignore"))
    parser._flush()
    return [
        make_chunk(path.name, heading, piece, n)
        for heading, text in parser.sections
        for n, piece in enumerate(split_long(text), start=1)
    ]


def load_text(path):
    """Markdown/text: split on '#' headings when present, otherwise by size."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    parts = re.split(r"\n(?=#{1,4} )", "\n" + text)
    chunks = []
    for part in parts:
        part = part.strip()
        if len(part) < 80:
            continue
        heading = part.splitlines()[0].lstrip("# ").strip() if part.startswith("#") else "text"
        for n, piece in enumerate(split_long(part), start=1):
            chunks.append(make_chunk(path.name, heading, piece, n))
    return chunks


RST_HEADING_CHARS = set("=-~^\"'`#*+")
RST_DROP = ("todo", "literalinclude", "include", "figure", "image", "toctree", "only", "raw", "role")


def _is_rule(line):
    s = line.strip()
    return len(s) >= 3 and len(set(s)) == 1 and s[0] in RST_HEADING_CHARS


def load_rst(path):
    """reStructuredText (Sphinx) docs: one chunk per heading, and one per `.. option::` block.

    Handles over+underlined titles, keeps the heading path, removes build-only markup and
    turns inline roles like :vlopt:`--trace <--trace>` into plain text.
    """
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    styles, path_titles, sections, body, option = [], [], [], [], None

    def flush():
        text = "\n".join(body).strip()
        if len(text) > 60 and path_titles:
            where = " > ".join(path_titles + ([f"option {option}"] if option else []))
            sections.append((where, text))

    i, skipping = 0, False
    while i < len(lines):
        line, stripped = lines[i], lines[i].strip()
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        # heading: (overline) title underline
        over = _is_rule(line) and i + 2 < len(lines) and lines[i + 2].strip() == stripped and nxt.strip()
        under = stripped and not _is_rule(line) and _is_rule(nxt) and len(nxt.strip()) >= len(stripped)
        if over or under:
            title = (nxt if over else line).strip()
            style = ("o" if over else "u") + (stripped if over else nxt.strip())[0]
            flush()
            body, option, skipping = [], None, False
            if style not in styles:
                styles.append(style)
            depth = styles.index(style)
            path_titles = path_titles[:depth] + [title.replace("`", "")]
            i += 3 if over else 2
            continue
        directive = re.match(r"\.\.\s+([\w-]+)::\s*(.*)", stripped)
        if directive and directive.group(1) == "option" and not line.startswith(" "):
            name = directive.group(2).strip()
            if option and not "\n".join(body).strip():  # stacked options share one description
                option += ", " + name
            else:
                flush()
                body, option = [], name
            skipping = False
            i += 1
            continue
        if skipping:
            if stripped == "" or line.startswith((" ", "\t")):
                i += 1
                continue
            skipping = False
        if directive and directive.group(1) in RST_DROP or stripped.startswith("SPDX-") or re.match(r"\.\.\s+_[^:]+:\s*$", stripped) or stripped == "..":
            skipping = directive is not None or stripped == ".."
            i += 1
            continue
        line = re.sub(r":[\w:-]+:`([^`<]*?)(?:\s*<[^>]+>)?`", r"\1", line).replace("\\<", "<").replace("\\>", ">").replace("&32;", " ")  # &32; = space in Verilator's RST
        body.append(line)
        i += 1
    flush()

    return [
        make_chunk(path.name, where, piece, n)
        for where, text in sections
        for n, piece in enumerate(split_long(text), start=1)
    ]


LOADERS = {".pdf": load_pdf, ".html": load_html, ".htm": load_html, ".md": load_text, ".txt": load_text, ".rst": load_rst}


def load_chunks():
    files = sorted(p for p in DOCS_DIR.rglob("*") if p.suffix.lower() in LOADERS)
    if not files:
        sys.exit(f"No docs found in {DOCS_DIR}. Add your VCS PDFs/HTML/text files there first.")
    chunks = []
    for path in files:
        print(f"Loading {path.name}...")
        chunks.extend(LOADERS[path.suffix.lower()](path))
    return chunks


# ---------- 2. embeddings (Ollama /api/embed, cached on disk) ----------

def _embed(texts):
    body = json.dumps({"model": EMBED_MODEL, "input": texts}).encode()
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/embed", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())["embeddings"]


QWEN_QUERY_INSTRUCT = (
    f"Given a question about the {os.getenv('TOOL_NAME', 'Synopsys VCS')} simulator, retrieve "
    "documentation passages (options, warnings, how-to sections) that answer it"
)


def generate_embeddings(texts, kind, batch=32):
    """kind is 'document' or 'query'. Each embedding model wants its own input format:

    - nomic-embed-text: 'search_document: ...' / 'search_query: ...'
    - qwen3-embedding: documents as-is, queries as 'Instruct: <task>\\nQuery: <question>'
    """
    if "nomic" in EMBED_MODEL:
        texts = [f"search_{kind}: {t}" for t in texts]
    elif "qwen3-embedding" in EMBED_MODEL and kind == "query":
        texts = [f"Instruct: {QWEN_QUERY_INSTRUCT}\nQuery: {t}" for t in texts]
    vectors = []
    for start in range(0, len(texts), batch):
        vectors.extend(_embed(texts[start:start + batch]))
        if len(texts) > batch:
            print(f"  embedded {min(start + batch, len(texts))}/{len(texts)}", end="\r")
    return vectors


def embed_documents_cached(docs):
    """Re-use embeddings from earlier runs; only embed chunks whose text changed."""
    cache = json.loads(CACHE_FILE.read_text()) if CACHE_FILE.exists() else {}
    if cache.get("model") != EMBED_MODEL:
        cache = {"model": EMBED_MODEL, "vectors": {}}
    keys = [hashlib.sha256(d["content"].encode()).hexdigest() for d in docs]
    missing = [(k, d) for k, d in zip(keys, docs) if k not in cache["vectors"]]
    if missing:
        print(f"Embedding {len(missing)} new chunks (first run on a big manual takes a few minutes)...")
        new = generate_embeddings([d["content"] for _, d in missing], "document")
        for (k, _), v in zip(missing, new):
            cache["vectors"][k] = v
        print()
    cache["vectors"] = {k: cache["vectors"][k] for k in keys}  # drop stale entries
    CACHE_FILE.write_text(json.dumps(cache))
    return [cache["vectors"][k] for k in keys]


# ---------- 3. vector index (cosine distance) ----------

def cosine_distance(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return 1 - dot / norm


class VectorIndex:
    def __init__(self):
        self.docs, self.vectors = [], []

    def add_documents(self, docs):
        self.docs.extend(docs)
        self.vectors.extend(embed_documents_cached(docs))

    def search(self, query, k):
        q = generate_embeddings([query], "query")[0]
        scored = [(doc, cosine_distance(q, v)) for doc, v in zip(self.docs, self.vectors)]
        scored.sort(key=lambda pair: pair[1])  # lower distance = closer
        return scored[:k]


# ---------- 4. BM25 index (lexical: VCS options, commands, error codes) ----------

OPTION_RE = re.compile(r"(?<![\w+-])(?:--?|\+)[a-z][\w+=-]*", re.I)  # -x, --x, +x+y


def tokenize(text):
    """Words plus whole VCS options, so '-debug_access+all' and '+vcs+lic+wait' match exactly.

    Also keeps the pieces ('debug_access', 'all') so partial queries still match.
    """
    text = text.lower()
    return re.findall(r"\w+", text) + [opt.rstrip("=") for opt in OPTION_RE.findall(text)]


class BM25Index:
    """field='content' searches the full chunk; field='location' searches only its heading /
    option title, so a short entry like 'option --coverage' can win on a title match."""

    def __init__(self, k1=1.5, b=0.75, field="content"):
        self.k1, self.b, self.field = k1, b, field
        self.docs, self.term_counts, self.lengths = [], [], []
        self.doc_freq = Counter()

    def add_documents(self, docs):
        for doc in docs:
            counts = Counter(tokenize(doc[self.field]))
            self.docs.append(doc)
            self.term_counts.append(counts)
            self.lengths.append(sum(counts.values()))
            self.doc_freq.update(counts.keys())
        self.avg_len = sum(self.lengths) / len(self.lengths)

    def idf(self, term):
        n, N = self.doc_freq.get(term, 0), len(self.docs)
        return math.log((N - n + 0.5) / (n + 0.5) + 1)

    def search(self, query, k):
        q_terms = [(t, self.idf(t)) for t in set(tokenize(query)) if t in self.doc_freq]
        results = []
        for doc, counts, doc_len in zip(self.docs, self.term_counts, self.lengths):
            score = 0.0
            for term, idf in q_terms:
                tf = counts.get(term, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_len)
                    score += idf * tf * (self.k1 + 1) / norm
            if score > 0:
                results.append((doc, 1 / (1 + score)))  # lower = better, like a distance
        results.sort(key=lambda pair: pair[1])
        return results[:k]


# ---------- 5. retriever: run every index, merge with RRF ----------

class Retriever:
    def __init__(self, *indexes, rrf_k=60):
        self.indexes, self.rrf_k = indexes, rrf_k

    def add_documents(self, docs):
        for index in self.indexes:
            index.add_documents(docs)

    def search(self, queries, k):
        """queries: one string or a list (multi-query). Every (query, index) ranking is fused with RRF."""
        if isinstance(queries, str):
            queries = [queries]
        scores, docs = {}, {}
        for query in queries:
            for index in self.indexes:
                for rank, (doc, _distance) in enumerate(index.search(query, max(k * 3, 20)), start=1):
                    docs[doc["id"]] = doc
                    scores[doc["id"]] = scores.get(doc["id"], 0) + 1 / (self.rrf_k + rank)
        best = sorted(scores, key=scores.get, reverse=True)[:k]
        return [(docs[i], scores[i]) for i in best]  # higher RRF score = better


# ---------- 6. answer with the LLM ----------

TOOL_NAME = os.getenv("TOOL_NAME", "Synopsys VCS")  # e.g. "Verilator" when using docs_verilator

SYSTEM = (
    f"You are an assistant for {TOOL_NAME}, a Verilog/SystemVerilog simulator. Answer ONLY "
    "from the documentation excerpts in <context>. Each excerpt starts with [file | page or "
    "section]; cite the file and page/section you used. Put commands and their options in "
    "code blocks, and copy option names exactly as written in the docs, including their - or "
    "+ prefix. Say which step an option belongs to (compile/build time, or runtime of the "
    "simulation executable) when the docs say it. If the answer is not in the context, say "
    "it isn't covered in the loaded docs. Never invent options or commands."
)


EXPAND = os.getenv("EXPAND", "1") == "1"  # multi-query expansion
# LLM picks the best chunks from a bigger pool. Off by default: with qwen3.5:4b it scored 5/6 vs
# 6/6 for multi-query alone on the Verilator test set. Worth re-testing with a bigger model.
RERANK = os.getenv("RERANK", "0") == "1"
RERANK_POOL = 15


def llm_text(prompt, max_tokens, system=None, temperature=None):
    kwargs = {"system": system} if system else {}
    if temperature is not None:
        # this SDK version has no `temperature` argument, so pass it straight through to Ollama
        kwargs["extra_body"] = {"temperature": temperature}
    message = client.messages.create(
        model=CHAT_MODEL,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
        thinking={"type": "disabled"},
        **kwargs,
    )
    # Ollama occasionally returns no content blocks at all; treat that as an empty reply
    return "".join(block.text for block in message.content or [] if block.type == "text").strip()


def expand_query(question):
    """Ask the LLM for extra search queries in the docs' own vocabulary (option names, warnings).

    These are only used for searching, so a wrong guess costs little: the answer still has to
    come from retrieved text.
    """
    # Ask for a section/feature name and a technical rewrite first, and an option name only if the
    # model is sure: guessed option names (e.g. --trace for "save state") used to flood the top 5
    # with the wrong options. Verilator eval: hit@5 14/18 -> 17/18, MRR 0.63 -> 0.88.
    prompt = (
        f"Question about {TOOL_NAME}: {question}\n\n"
        f"Write 3 short search queries to find the answer in the {TOOL_NAME} reference manual:\n"
        "1. the name of the manual section or feature that covers this (e.g. a concept like "
        "'Save/Restore', 'Profiling', 'DPI', 'Multithreading', 'Coverage'), plus 2-4 key words\n"
        "2. the question rewritten with the technical terms the manual would use\n"
        "3. the exact command-line option, warning or directive name ONLY if you are sure it "
        "exists; otherwise another keyword phrase\n"
        "If the question has several parts, cover each part. One query per line, no numbering, "
        "no explanation."
    )
    lines = llm_text(prompt, 150, temperature=0).splitlines()  # temperature 0 = repeatable retrieval
    queries = [re.sub(r"^[\s\-*\d.)\"']+|[\"']+$", "", line).strip() for line in lines]
    return [q for q in queries if q][:3]


def rerank(question, candidates, k):
    """Show the LLM a numbered list of candidate excerpts and let it choose the k most useful."""
    listing = "\n\n".join(
        f"[{i}] {doc['source']} | {doc['location']}\n{doc['content'].split(chr(10), 2)[-1][:300]}"
        for i, (doc, _) in enumerate(candidates)
    )
    prompt = (
        f"Question: {question}\n\nCandidate excerpts from the {TOOL_NAME} docs:\n\n{listing}\n\n"
        f"Which {k} excerpts are most useful for answering the question? Prefer excerpts that "
        "directly define the option, warning or command asked about, and cover every part of "
        f"the question. Reply with only the {k} numbers, best first, comma-separated."
    )
    picked = []
    for n in re.findall(r"\d+", llm_text(prompt, 60, temperature=0)):
        i = int(n)
        if i < len(candidates) and i not in picked:
            picked.append(i)
    for i in range(len(candidates)):  # top up with RRF order if the model returned too few
        if len(picked) >= k:
            break
        if i not in picked:
            picked.append(i)
    return [candidates[i] for i in picked[:k]]


def retrieve(question, retriever, show_chunks=False):
    queries = [question] + (expand_query(question) if EXPAND else [])
    if show_chunks and len(queries) > 1:
        print("  queries:", " | ".join(queries))
    if RERANK:
        hits = rerank(question, retriever.search(queries, RERANK_POOL), TOP_K)
    else:
        hits = retriever.search(queries, TOP_K)
    if show_chunks:
        for doc, score in hits:
            print(f"  [{score:.4f}] {doc['source']} | {doc['location']}")
        print()
    return hits


def answer(question, retriever, show_chunks=False):
    hits = retrieve(question, retriever, show_chunks)
    context = "\n\n---\n\n".join(doc["content"] for doc, _ in hits)
    return llm_text(f"<context>\n{context}\n</context>\n\nQuestion: {question}", 1500, system=SYSTEM)


def build_retriever():
    docs = load_chunks()
    retriever = Retriever(VectorIndex(), BM25Index(), BM25Index(field="location"))
    retriever.add_documents(docs)
    files = len({d["source"] for d in docs})
    print(f"Indexed {len(docs)} chunks from {files} file(s); answering with {CHAT_MODEL}.\n")
    return retriever


def main():
    args = sys.argv[1:]
    show = "--show-chunks" in args
    args = [a for a in args if a != "--show-chunks"]
    retriever = build_retriever()

    if args:
        print(answer(" ".join(args), retriever, show))
        return

    while True:
        try:
            question = input(f"Ask about {TOOL_NAME} (or 'exit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit", ""}:
            break
        print("\n" + answer(question, retriever, show) + "\n")


if __name__ == "__main__":
    main()
