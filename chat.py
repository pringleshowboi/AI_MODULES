# chat.py
import ollama
from qdrant_client import QdrantClient
from config import *

# Connect to Proxmox
client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

def ask_wiki(query):
    # 1. Embed the question
    # Nomic-embed requires 'search_query: ' prefix for the prompt
    print("  -> Generating embedding...")
    embed_response = ollama.embed(model=EMBED_MODEL, input=f"search_query: {query}")
    query_vector = embed_response['embeddings'][0]

    # 2. Search Qdrant (Using the newer 'query_points' method for compatibility)
    print("  -> Searching Proxmox DB...")
    try:
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=5
        ).points
    except AttributeError:
        # Fallback if your version specifically wants .search
        results = client.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_vector,
            limit=5
        )

    if not results:
        return {"answer": "No relevant info found.", "sources": []}

    # 3. Build Context
    context_blocks = []
    sources = set()
    for r in results:
        sources.add(r.payload['title'])
        context_blocks.append(f"Source [{r.payload['title']}]: {r.payload['text']}")
    
    context_text = "\n\n".join(context_blocks)

    # 4. Generate Answer
    print(f"  -> Reasoning with {LLM_MODEL}...")
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Answer the question using ONLY the provided Wikipedia context. Always cite your sources."},
        {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {query}"}
    ]
    
    output = ollama.chat(model=LLM_MODEL, messages=messages)
    
    return {
        "answer": output['message']['content'],
        "sources": list(sources)
    }

if __name__ == "__main__":
    print(f"--- Wikipedia RAG Online ---")
    while True:
        q = input("\nAsk Wikipedia: ")
        if q.lower() in ['exit', 'quit']: break
        res = ask_wiki(q)
        print(f"\nANSWER:\n{res['answer']}\n\nSOURCES: {', '.join(res['sources'])}")