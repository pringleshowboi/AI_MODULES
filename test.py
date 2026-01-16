from qdrant_client import QdrantClient
import ollama

client = QdrantClient(host="localhost", port=6333)

# Search for relevant chunks
query = "What is machine learning?"
query_vector = ollama.embed(model="nomic-embed-text", input=[f"search_query: {query}"])['embeddings'][0]

results = client.search(
    collection_name="wikipedia",
    query_vector=query_vector,
    limit=3
)

# Show results
for result in results:
    print(f"\n📄 {result.payload['title']}")
    print(f"Score: {result.score:.3f}")
    print(f"Text: {result.payload['text'][:200]}...")