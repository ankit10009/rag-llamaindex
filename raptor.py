import numpy as np
from llama_index.core import SimpleDirectoryReader, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

Settings.llm = OpenAI(model="gpt-6-luna", temperature=0)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

# 1. Chunk the essay (same 512/50 as before, for comparability)
documents = SimpleDirectoryReader("./data").load_data()
splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
nodes = splitter.get_nodes_from_documents(documents)
chunks = [n.get_content() for n in nodes]
print(f"{len(chunks)} chunks")

# 2. Embed all chunks -> matrix of shape (n_chunks, 1536)
embeddings = np.array(Settings.embed_model.get_text_embedding_batch(chunks))
print("Embedding matrix:", embeddings.shape)

# 3. Reduce dimensions: GMM struggles in 1536-D with only ~40 points
reduced = PCA(n_components=10, random_state=42).fit_transform(embeddings)

# 4. Soft-cluster into 8 groups
gmm = GaussianMixture(n_components=8, random_state=42).fit(reduced)
probs = gmm.predict_proba(reduced)   # shape (n_chunks, 8), rows sum to 1

# 5. Assign each chunk to every cluster where p > 0.1
for k in range(8):
    members = [i for i in range(len(chunks)) if probs[i, k] > 0.1]
    print(f"\nCluster {k}: {len(members)} chunks -> {members}")

# 6. Peek at each cluster's chunks (first 120 chars each)
for k in range(8):
    members = [i for i in range(len(chunks)) if probs[i, k] > 0.1]
    print(f"\n=== Cluster {k} ===")
    for i in members:
        print(i, chunks[i][:120].replace("\n", " "))

# 7. Summarize each cluster -> level-2 tree nodes
summaries = []
for k in range(8):
    members = [i for i in range(len(chunks)) if probs[i, k] > 0.1]
    cluster_text = "\n\n".join(chunks[i] for i in members)
    prompt = (
        "Summarize the following excerpts from Paul Graham's essay "
        "in 3-4 sentences. Preserve key names, companies, places, "
        "and dates. Focus on the main theme.\n\n"
        f"{cluster_text}"
    )
    summary = Settings.llm.complete(prompt).text.strip()
    summaries.append(summary)
    print(f"\n=== Summary {k} (from chunks {members}) ===\n{summary}")

# 8. Collapsed tree: leaves + summaries in one index
from llama_index.core import Document, VectorStoreIndex

all_texts = chunks + summaries
all_docs = [
    Document(text=t, metadata={"level": 0 if i < len(chunks) else 1})
    for i, t in enumerate(all_texts)
]
index = VectorStoreIndex.from_documents(all_docs)
query_engine = index.as_query_engine(similarity_top_k=5)

questions = [
    "What companies did Paul Graham found?",
    "Where did Paul Graham study?",
    "What did Paul Graham do immediately after Cornell?",
    "What are the main themes of Paul Graham's life and work?",
]
for q in questions:
    response = query_engine.query(q)
    print(f"\nQ: {q}\nA: {response}")
    for node in response.source_nodes:
        level = node.node.metadata.get("level")
        snippet = node.node.get_content()[:100].replace("\n", " ")
        print(f"  [level {level}, score {node.score:.3f}] {snippet}")