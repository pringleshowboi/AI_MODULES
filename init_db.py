# init_db.py
from qdrant_client import QdrantClient, models
from config import *

client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

def setup_collection():
    if client.collection_exists(COLLECTION_NAME):
        print(f"Collection {COLLECTION_NAME} already exists.")
        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=768,             # Dimension for nomic-embed-text
            distance=models.Distance.COSINE,
            on_disk=True          # Keeps raw vectors on disk to save RAM
        ),
        quantization_config=models.BinaryQuantization(
            binary=models.BinaryQuantizationConfig(
                always_ram=True,  # Keep the tiny binary index in RAM for speed
            ),
        ),
    )
    print(f"Collection {COLLECTION_NAME} created on Proxmox.")

if __name__ == "__main__":
    setup_collection()