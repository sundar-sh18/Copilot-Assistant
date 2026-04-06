# create_index.py

import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

PDF_PATH = "Bharatiya Vayuyan Adhiniyam 2024.pdf"
INDEX_FILE = "pdf_index.faiss"
CHUNKS_FILE = "pdf_chunks.pkl"

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text

def create_chunks(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def main():
    print("Starting PDF indexing...")
    # 1. Extract and chunk text
    full_text = extract_text_from_pdf(PDF_PATH)
    text_chunks = create_chunks(full_text)
    print(f"Created {len(text_chunks)} text chunks.")

    # 2. Create embeddings
    print("Loading embedding model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("Creating embeddings for chunks...")
    embeddings = model.encode(text_chunks, show_progress_bar=True)
    embeddings = np.array(embeddings).astype('float32')
    
    # 3. Build FAISS index
    print("Building FAISS index...")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    # 4. Save index and chunks
    faiss.write_index(index, INDEX_FILE)
    with open(CHUNKS_FILE, 'wb') as f:
        pickle.dump(text_chunks, f)

    print("\nIndexing complete!")
    print(f"Index saved to: {INDEX_FILE}")
    print(f"Chunks saved to: {CHUNKS_FILE}")

if __name__ == "__main__":
    main()