# RAG with LlamaIndex — Vector Search, GraphRAG, RAPTOR, and ColBERT

A hands-on learning project exploring retrieval-augmented generation (RAG)
techniques on a single corpus: Paul Graham's autobiographical essay
(~13,800 words). Same corpus, same benchmark questions, different
retrievers — so results are directly comparable. The essay is not included
in this repository; obtain it from [Paul Graham's website](https://paulgraham.com/worked.html)
and save it as `data/paul_graham_essay.txt` before running the examples.

## Benchmark questions

1. What companies did Paul Graham found? *(lexical/entity)*
2. Where did Paul Graham study? *(entity aggregation)*
3. What did Paul Graham do immediately after Cornell? *(temporal/relational)*

## Part 1 — Vector RAG (Dec 9, 2026)

Local stack: Ollama (`qwen3:4b` LLM, `nomic-embed-text` embeddings),
LlamaIndex `VectorStoreIndex`, 40 chunks.

- `similarity_top_k=3` retrieved Y Combinator chunks for the Viaweb
  question → wrong answer. Retrieval failure, not generation failure.
- `top_k=8` fixed it (saving chunks ranked 5th–6th; all scores in a
  narrow 0.658–0.678 band).
- Temporal question still failed: answered RISD instead of Harvard.

**Lesson:** chunk similarity cannot answer relational/temporal questions.

## Part 2 — GraphRAG with Neo4j (Dec 12–13, 2026)

Stack: Neo4j Community (Homebrew, Bolt `localhost:7687`),
LlamaIndex `PropertyGraphIndex` + `Neo4jPropertyGraphStore`,
OpenAI `gpt-6-luna` for extraction, `text-embedding-3-small` embeddings.

### Free-form extraction (`SimpleLLMPathExtractor`)
- 780 entities, 574 chunk→entity `MENTIONS` links.
- Relationship types were raw verbs: `Was`, `Wrote`, `Became`, `Had`…
- Entity resolution failure: "Paul graham" fragmented into 8+ nodes
  ("Paul graham and robert", "Paul graham's attention",
  "Blood clot that led to paul graham's mother's stroke").
- `Y Combinator` vs `Yc` as separate entities.

### Schema-guided extraction (`SchemaLLMPathExtractor`, `strict=True`)
Ontology: entities `PERSON / COMPANY / UNIVERSITY / PLACE / PRODUCT`;
relations `FOUNDED / WORKED_AT / STUDIED_AT / WROTE / MOVED_TO / MET`.

- 206 entities (down from 780); only the 6 allowed relationship types.
- `Paul Graham -[FOUNDED]-> Viaweb / Y Combinator / Aspra`
- `Paul Graham -[STUDIED_AT]-> Cornell / Harvard / RISD / Accademia`
- Remaining flaws: `YC` still fragmented 3 ways (entity resolution is a
  separate problem), generic `college` entity, file-name metadata leak.

**Lesson:** ontology trades recall for precision and queryability.

### Querying — retriever choice matters
- Default vector retriever missed facts present in the graph
  ("Where did he study?" → only "college").
- Hybrid `TextToCypherRetriever` + `VectorContextRetriever`:
  all 3 benchmark questions answered correctly, including the temporal
  one vector RAG failed.

## Part 3 — RAPTOR (Dec 14, 2026)

Recursive Abstractive Processing for Tree-Organized Retrieval:
cluster chunk embeddings, summarize each cluster with an LLM, and
index the summaries alongside the raw chunks ("collapsed tree").

Stack: OpenAI `text-embedding-3-small` embeddings, scikit-learn
PCA + GaussianMixture, `gpt-6-luna` for summarization.

### Build
- 40 chunks (512/50, same as before) → embedding matrix (40, 1536).
- PCA reduces 1536-D → 10-D. Reason: a full-covariance GMM needs
  d + d(d+1)/2 parameters per cluster — ~1.18M at d=1536 vs 65 at
  d=10 — and 40 points cannot support the former.
- GMM with 8 components, soft assignment at p > 0.1.
  Cluster sizes: [10, 7, 8, 4, 1, 4, 5, 1].
- No chunk cleared p > 0.1 for a second cluster: the model is
  soft, but the result was effectively a hard partition.
- Clusters were mostly consecutive chunk ranges (early life,
  painting, Viaweb, post-Yahoo writing, YC, Lisp/Bel), with two
  singletons and a few strays (e.g. a still-life painting chunk
  inside the Viaweb cluster; footnote chunks clustered oddly —
  embeddings capture style as well as topic).
- Each cluster summarized into a level-2 node (3-4 sentences,
  prompt explicitly preserves names, companies, places, dates).
  Singleton summaries are mere paraphrases.

### Querying — collapsed tree (40 leaves + 8 summaries, top_k=5)
- Companies founded: Viaweb, Y Combinator (Aspra missed —
  GraphRAG had it; abstraction loses facts).
- Where he studied: Cornell, Harvard, RISD, Accademia — correct.
- Immediately after Cornell: Harvard — temporal benchmark
  PASSED (plain vector RAG failed it in Part 1).
- Global themes question: strongest answer of the three
  approaches so far. This is what RAPTOR is built for.
- Surprise: all 20 retrieved nodes were level-1 summaries, zero
  leaves. Short, entity-dense summaries outscore long, diluted
  leaf chunks — summaries can crowd leaves out entirely, which
  is dangerous for specific-fact questions. Production fixes:
  per-level retrieval quotas, reranking, or query routing.

**Lesson:** RAPTOR trades leaf-level precision for thematic
coverage. Summaries must be cached, not regenerated — wording
changed between runs despite temperature=0.

## Part 4 — ColBERT (Dec 17, 2026)

Late interaction: one 128-dim vector per token instead of one vector
per chunk. Scoring is MaxSim — for each query token, take its best
matching document token, then sum. Queries are padded to 32 tokens
with [MASK] augmentation tokens, which also match and contribute.

Stack: PyLate, `lightonai/colbertv2.0`, manual MaxSim in NumPy
(no index — 121 chunks scored directly, as a reranker would).

### Build

- First run reused the 512/50 chunking: 37 chunks via
  `SentenceSplitter.split_text()` (node-based path gave 40 earlier —
  same settings, different count).
- Aspra's only chunk ranked #2 for "What companies did Paul Graham
  found?" — rare-token matching surfacing a fact RAPTOR's summaries
  lost.
- But one Bel/essays chunk ranked #1 on ALL FOUR benchmark questions,
  by large margins (16.40 vs 10.14 on "Where did he study?").

### Diagnosis — the name trap

- Token-vector norms were exactly 1.000 (not a normalization bug).
- Mask tokens contributed 12.26 of the winning chunk's score vs
  1.63 from real query tokens.
- Shrinking chunks to 160/16 (121 chunks, max 149 token vectors)
  did not fix it — the same passage still won everything.
- Sanity check on the model's documented example reproduced exact
  scores (Mars 27.19, Venus 12.80): model and scoring path correct.
- Root cause: that chunk contains "Does Paul Graham still code?" —
  the ONLY occurrence of "Paul Graham" in the essay, which is
  first-person throughout. Every benchmark question contains the
  name; the answer-bearing chunks say "I".
- Removing the name from the questions immediately produced
  sensible rankings (YC chunk #1 for founded, Cornell chunks for
  after-Cornell) with healthier scores (13–18).

**Lesson:** token-level exact matching is brittle to entity mismatch
between query and corpus. Production fixes: use ColBERT as a
reranker over first-stage candidates, rewrite queries, or prepend
contextual headers (title/author) to each chunk. Storage is the
other cost: 15,613 token vectors × 128 dims for one essay, vs 121
single vectors for dense retrieval — hence PLAID compression.

## Gotchas hit along the way

- Local 4B model extraction timed out (thinking mode + slow generation);
  a small paid model did full extraction in ~30s for ~1 cent.
- `RuntimeError: Event loop is closed` in `PropertyGraphIndex.from_documents`
  — known LlamaIndex issue: two `asyncio.run()` embedding phases reuse one
  httpx client. Fix: `use_async=False`.
- `SchemaLLMPathExtractor` needs `Literal[...]` types for
  `possible_entities` / `possible_relations`, not plain lists.
- Neo4j needs APOC (`apoc.meta.data`) for LlamaIndex schema introspection:
  copy the jar from `labs/` to `plugins/`, set
  `dbms.security.procedures.unrestricted=apoc.*`.

## Setup

```bash
uv sync
mkdir -p data
# Save the essay from https://paulgraham.com/worked.html as:
# data/paul_graham_essay.txt
export OPENAI_API_KEY="sk-..."   # or put it in ~/.zshrc
neo4j console                    # separate terminal
uv run python graph_rag.py       # build the graph
uv run python graph_query.py     # query it
uv run python raptor.py          # RAPTOR tree + benchmark queries
uv run python colbert_small.py    # ColBERT MaxSim + benchmark queries
```

## Roadmap

- [ ] SPLADE (learned sparse retrieval)
- [ ] Structured retrieval (text-to-SQL, DuckDB)
- [ ] PageIndex (vectorless tree-index RAG)
- [ ] Entity deduplication pass