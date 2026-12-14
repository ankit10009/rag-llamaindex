# RAG with LlamaIndex — From Vector Search to GraphRAG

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
```

## Roadmap

- [ ] RAPTOR (recursive tree summarization)
- [ ] ColBERT (late interaction / MaxSim)
- [ ] SPLADE (learned sparse retrieval)
- [ ] Structured retrieval (text-to-SQL, DuckDB)
- [ ] PageIndex (vectorless tree-index RAG)
- [ ] Entity deduplication pass