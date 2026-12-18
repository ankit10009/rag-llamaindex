from llama_index.core.node_parser import SentenceSplitter
from pylate import models
import numpy as np

# Same corpus, same chunking as vector / GraphRAG / RAPTOR
text = open("data/paul_graham_essay.txt").read()
splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
chunks = splitter.split_text(text)
print("chunks:", len(chunks))

# ColBERT model: one 128-dim vector per token
model = models.ColBERT(model_name_or_path="lightonai/colbertv2.0")

doc_embs = model.encode(chunks, is_query=False, show_progress_bar=True)
print("doc 0 token vectors:", doc_embs[0].shape)

query = "What companies did Paul Graham found?"
q_emb = model.encode([query], is_query=True)[0]
print("query token vectors:", q_emb.shape)

# Manual MaxSim: for each query token, best doc token; then sum
scores = []
for d in doc_embs:
    sims = q_emb @ d.T          # (query_tokens, doc_tokens)
    scores.append(sims.max(axis=1).sum())

top = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:5]


for i in top:
    print(f"\nchunk {i}  score {scores[i]:.2f}")
    print(chunks[i][:300].replace("\n", " "))

print("\n--- diagnosis ---")
ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
for i in ranked[:5]:
    print(f"chunk {i}: score {scores[i]:.2f}, tokens {doc_embs[i].shape[0]}")

for word in ["Viaweb", "Aspra", "founded", "Y Combinator"]:
    hits = [i for i, c in enumerate(chunks) if word.lower() in c.lower()]
    print(word, "in chunks", hits,
          "ranks", [ranked.index(i) + 1 for i in hits])

print("\n--- all benchmarks ---")
questions = [
    "What companies did Paul Graham found?",
    "Where did Paul Graham study?",
    "What did Paul Graham do immediately after Cornell?",
    "What are the main themes of Paul Graham's life and work?",
]
for q in questions:
    qe = model.encode([q], is_query=True)[0]
    sc = [float((qe @ d.T).max(axis=1).sum()) for d in doc_embs]
    top5 = sorted(range(len(chunks)), key=lambda i: sc[i], reverse=True)[:5]
    print("\nQ:", q)
    for i in top5:
        print(f"  chunk {i}  {sc[i]:.2f}  {chunks[i][:100].strip()!r}")


print("\n--- mask check ---")
tok = model.tokenizer
q_ids = tok.encode("Where did Paul Graham study?")
print("real query tokens:", len(q_ids), tok.convert_ids_to_tokens(q_ids))
n_real = len(q_ids)
for i in [32, 6, 5]:
    sims = qe @ doc_embs[i].T
    print(f"chunk {i}: real-token MaxSim {sims[:n_real].max(axis=1).sum():.2f}  "
          f"mask MaxSim {sims[n_real:].max(axis=1).sum():.2f}")

print("\n--- chunk 32 full text ---")
print(chunks[32])
print("chars:", len(chunks[32]))

print("\n--- alone vs batch ---")
solo = model.encode([chunks[32]], is_query=False)[0]
print("solo shape:", solo.shape, "batch shape:", doc_embs[32].shape)
print("same vectors?", np.allclose(solo, doc_embs[32], atol=1e-5))
sims = qe @ doc_embs[32].T
print("full 273 tokens:", sims.max(axis=1).sum())
print("first 180 only:", (qe @ doc_embs[32][:180].T).max(axis=1).sum())
print("tokens 180+ only:", (qe @ doc_embs[32][180:].T).max(axis=1).sum())