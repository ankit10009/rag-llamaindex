import getpass
from llama_index.core import PropertyGraphIndex, Settings
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from llama_index.llms.openai import OpenAI

from llama_index.core.indices.property_graph import (
    TextToCypherRetriever,
    VectorContextRetriever,
)

Settings.llm = OpenAI(model="gpt-6-luna", temperature=0)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

graph_store = Neo4jPropertyGraphStore(
    username="neo4j",
    password=getpass.getpass("Neo4j password: "),
    url="bolt://localhost:7687",
)

cypher_retriever = TextToCypherRetriever(graph_store, llm=Settings.llm)
vector_retriever = VectorContextRetriever(
    graph_store, embed_model=Settings.embed_model, similarity_top_k=5
)

index = PropertyGraphIndex.from_existing(
    property_graph_store=graph_store,
    use_async=False,
)

query_engine = index.as_query_engine(
    sub_retrievers=[cypher_retriever, vector_retriever],
    include_text=True,
)

questions = [
    "What companies did Paul Graham found?",
    "Where did Paul Graham study?",
    "What did Paul Graham do immediately after Cornell?",
]

for q in questions:
    print("\nQ:", q)
    print("A:", query_engine.query(q))