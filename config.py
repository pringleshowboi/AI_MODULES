# config.py
# Proxmox Qdrant Settings
QDRANT_HOST = "192.168.8.127"
QDRANT_PORT = 6333
COLLECTION_NAME = "wikipedia_en"

# Local AI Settings (Ollama on your PC)
EMBED_MODEL = "nomic-embed-text:latest"
LLM_MODEL = "llama3.1:latest" # Recommended for your 4060's 8GB VRAM

# Data Path
WIKI_DUMP_PATH = "enwiki-20251101-pages-articles-multistream.xml.bz2"

# RAG Hyperparameters
CHUNK_SIZE = 800  # Characters per chunk
CHUNK_OVERLAP = 100
BATCH_SIZE = 50   # Articles to process before sending to Proxmox