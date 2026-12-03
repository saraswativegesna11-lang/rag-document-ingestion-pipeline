# Databricks notebook source
# Reference notebook: the same chunks, served by Mosaic AI Vector Search.
# Not executed in CI (needs a Databricks workspace with Unity Catalog + Vector Search).
# Auth comes from the notebook context - no tokens in code.

# COMMAND ----------
# MAGIC %pip install databricks-vectorsearch
# MAGIC %pip install -e ..

# COMMAND ----------
from dataclasses import asdict

from databricks.vector_search.client import VectorSearchClient

from ragpipe.chunking import chunk_document
from ragpipe.documents import load_directory

CATALOG, SCHEMA = "dev", "rag"
SOURCE_TABLE = f"{CATALOG}.{SCHEMA}.doc_chunks"
INDEX_NAME = f"{CATALOG}.{SCHEMA}.doc_chunks_index"
ENDPOINT = "rag-demo-endpoint"
DOCS_VOLUME = f"/Volumes/{CATALOG}/{SCHEMA}/docs"

# COMMAND ----------
# 1) Chunk documents into a Delta table with Change Data Feed enabled (required for Delta Sync)
rows = []
for doc in load_directory(DOCS_VOLUME):
    for c in chunk_document(doc):
        rows.append({**asdict(c), "embed_text": c.embed_text})

spark.createDataFrame(rows).write.mode("overwrite").saveAsTable(SOURCE_TABLE)  # noqa: F821
spark.sql(f"ALTER TABLE {SOURCE_TABLE} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")  # noqa: F821

# COMMAND ----------
# 2) Create (once) a Vector Search endpoint and a Delta Sync index with managed embeddings
vsc = VectorSearchClient()
if ENDPOINT not in [e["name"] for e in vsc.list_endpoints().get("endpoints", [])]:
    vsc.create_endpoint(name=ENDPOINT, endpoint_type="STANDARD")

index = vsc.create_delta_sync_index(
    endpoint_name=ENDPOINT,
    index_name=INDEX_NAME,
    source_table_name=SOURCE_TABLE,
    pipeline_type="TRIGGERED",
    primary_key="chunk_id",
    embedding_source_column="embed_text",
    embedding_model_endpoint_name="databricks-gte-large-en",
)

# COMMAND ----------
# 3) After each re-chunk, sync and query
index = vsc.get_index(endpoint_name=ENDPOINT, index_name=INDEX_NAME)
index.sync()
results = index.similarity_search(
    query_text="How long is raw landing data retained?",
    columns=["chunk_id", "doc_id", "section", "text"],
    num_results=3,
)
display(results)  # noqa: F821
