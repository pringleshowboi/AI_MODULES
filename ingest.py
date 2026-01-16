# ingest.py
import bz2
import xml.etree.ElementTree as ET
import mwparserfromhell
import ollama
from qdrant_client import QdrantClient, models
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm
from config import *

client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

def get_wiki_pages(limit=None):
    count = 0
    with bz2.open(WIKI_DUMP_PATH, "rb") as f:
        # iterparse is essential for 15GB RAM; it processes XML tag by tag
        context = ET.iterparse(f, events=("end",))
        for event, elem in context:
            if elem.tag.endswith("page"):
                title = elem.findtext("{*}title")
                ns = elem.findtext("{*}ns")
                # ns=0 is a standard article. Filter out Redirects/Templates.
                if ns == "0":
                    raw_text = elem.findtext("{*}revision/{*}text")
                    if raw_text and "#REDIRECT" not in raw_text.upper():
                        clean_text = mwparserfromhell.parse(raw_text).strip_code()
                        yield {"title": title, "text": clean_text}
                        count += 1
                
                elem.clear() # Frees memory from processed XML tags
                if limit and count >= limit: break

def run_ingestion():
    print("Starting Ingestion (Test run: first 1000 articles)...")
    points = []
    global_id = 0

    # Increase limit once you confirm this works!
    for page in tqdm(get_wiki_pages(limit=1000)):
        chunks = splitter.split_text(page['text'])
        
        # Batch embedding for speed on your RTX 4060
        # Nomic-embed requires 'search_document: ' prefix
        prefixed_chunks = [f"search_document: {c}" for c in chunks]
        try:
            embeddings = ollama.embed(model=EMBED_MODEL, input=prefixed_chunks)['embeddings']
            
            for i, emb in enumerate(embeddings):
                points.append(models.PointStruct(
                    id=global_id,
                    vector=emb,
                    payload={"title": page['title'], "text": chunks[i]}
                ))
                global_id += 1

            if len(points) >= BATCH_SIZE * 5: # Upload in larger batches to server
                client.upsert(collection_name=COLLECTION_NAME, points=points)
                points = []
        except Exception as e:
            print(f"Error embedding {page['title']}: {e}")

    if points:
        client.upsert(collection_name=COLLECTION_NAME, points=points)

if __name__ == "__main__":
    run_ingestion()