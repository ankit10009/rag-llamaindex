from llama_index.core.node_parser import SentenceSplitter
from pylate import models

text = open("data/paul_graham_essay.txt").read()
splitter = SentenceSplitter(chunk_size=160, chunk_overlap=16)
chunks = splitter.split_text(text)
print("chunks:", len(chunks))

model = models.ColBERT(model_name_or_path="lightonai/colbertv2.0")
doc_embs = model.encode(chunks, is_query=False, show_progress_bar=True)
lens = [d.shape[0] for d in doc_embs]
print("token vectors per chunk: min", min(lens), "max", max(lens),
      "total", sum(lens))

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

print("\n--- sanity ---")
q = model.encode(["Which planet is known as the Red Planet?"], is_query=True)[0]
docs = model.encode([
    "Venus is often called Earth's twin because of its similar size and proximity.",
    "Mars, known for its reddish appearance, is often referred to as the Red Planet.",
], is_query=False)
for name, d in zip(["Venus", "Mars"], docs):
    print(name, float((q @ d.T).max(axis=1).sum()))
print("query shape:", q.shape)

print("\n--- name check ---")
print("chunks containing 'Paul Graham':",
      [i for i, c in enumerate(chunks) if "Paul Graham" in c])
for q in ["What companies were founded?",
          "Where did he study?",
          "What did he do immediately after Cornell?"]:
    qe = model.encode([q], is_query=True)[0]
    sc = [float((qe @ d.T).max(axis=1).sum()) for d in doc_embs]
    top5 = sorted(range(len(chunks)), key=lambda i: sc[i], reverse=True)[:5]
    print("\nQ:", q)
    for i in top5:
        print(f"  chunk {i}  {sc[i]:.2f}  {chunks[i][:100].strip()!r}")