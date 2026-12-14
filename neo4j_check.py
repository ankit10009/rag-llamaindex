from getpass import getpass
from neo4j import GraphDatabase

password = getpass("Neo4j password: ")

driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", password))

with driver.session() as session:
    result = session.run(
        "MATCH (n)-[r]->(m) RETURN n.name AS from_name, type(r) AS rel, m.name AS to_name"
    )
    for record in result:
        print(record["from_name"], "-[" + record["rel"] + "]->", record["to_name"])

driver.close()