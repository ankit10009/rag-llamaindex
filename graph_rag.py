import getpass
from llama_index.core import PropertyGraphIndex, SimpleDirectoryReader, Settings
from llama_index.core.indices.property_graph import SchemaLLMPathExtractor
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from llama_index.llms.openai import OpenAI
from typing import Literal

Settings.llm = OpenAI(model="gpt-6-luna", temperature=0)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
Settings.chunk_size = 512
Settings.chunk_overlap = 50

entities = Literal["PERSON", "COMPANY", "UNIVERSITY", "PLACE", "PRODUCT"]
relations = Literal["FOUNDED", "WORKED_AT", "STUDIED_AT", "WROTE", "MOVED_TO", "MET"]

documents = SimpleDirectoryReader("./data").load_data()

graph_store = Neo4jPropertyGraphStore(
    username="neo4j",
    password=getpass.getpass("Neo4j password: "),
    url="bolt://localhost:7687",
)

extractor = SchemaLLMPathExtractor(
    llm=Settings.llm,
    possible_entities=entities,
    possible_relations=relations,
    kg_validation_schema={
        "PERSON": ["FOUNDED", "WORKED_AT", "STUDIED_AT", "WROTE", "MOVED_TO", "MET"],
        "COMPANY": ["FOUNDED"],
    },
    strict=True,
)

index = PropertyGraphIndex.from_documents(
    documents,
    property_graph_store=graph_store,
    kg_extractors=[extractor],
    show_progress=True,
    use_async=False,
)

print("Graph built. Check Neo4j Browser.")