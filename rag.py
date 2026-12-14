from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

# 1. Configure the two local models
Settings.llm = Ollama(model="qwen3:4b", request_timeout=300.0, context_window=8192)
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")

# 2. Chunking settings
Settings.chunk_size = 512
Settings.chunk_overlap = 50

# 3. Load documents from the data folder
documents = SimpleDirectoryReader("data").load_data()
print(f"Loaded {len(documents)} document(s)")

# 4. Build the vector index (chunk -> embed -> store)
index = VectorStoreIndex.from_documents(documents, show_progress=True)

# 5. Ask a question
query_engine = index.as_query_engine(similarity_top_k=3)

questions = [
    "What did the author do immediately after graduating from Cornell?",
    "What company did the author co-found in 1995, with whom, and what did it build?",
    "Why did the author start the Summer Founders Program?",
]

for question in questions:
    print(f"\n===== QUESTION: {question} =====")
    response = query_engine.query(question)
    print("\n--- ANSWER ---")
    print(response)
    print("\n--- SOURCES ---")
    for i, source in enumerate(response.source_nodes, start=1):
        print(f"[{i}] score={source.score:.3f}  {source.node.get_content()[:120]!r}")