from langchain_text_splitters import RecursiveCharacterTextSplitter

MODEL_NAME = "all-MiniLM-L6-v2"

with open('feed.txt', 'r', encoding='utf-8') as f:
    text_content = f.read()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len
)

chunks = text_splitter.split_text(text_content)

# for chunk in chunks:
#     print(f"Chunk: {chunk[:100]}...")  

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

embedding_fn = SentenceTransformerEmbeddingFunction(model_name=MODEL_NAME)

client = chromadb.PersistentClient(path="./vector_db")

# TABLE CREATED IN THE VECTOR DB
collection = client.get_or_create_collection(
    name="news_feed",
    embedding_function=embedding_fn
)

ids = []
documents = []
metadatas = []

for i, chunk in enumerate(chunks):
    ids.append(str(i))
    documents.append(chunk["text"])
    metadatas.append({
        "title": chunk.get("title", ""),
        "published": chunk.get("published", "")
    })

collection.add(
    ids=ids,
    documents=documents,
    metadatas=metadatas
)

print(f"Successfully stored {len(chunks)} chunks into ChromaDB!")