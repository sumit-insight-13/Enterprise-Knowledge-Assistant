from loaders.pdf_loader import PDFLoader
from preprocessing.chunking import TextChunker
from embeddings.embedding_model import EmbeddingModel
from vectorstore.faiss_db import FAISSVectorStore
from services.rag_pipeline import RAGPipeline

# Load PDF
documents = PDFLoader(
    r"data\sample_docs\model_testing_pdf.pdf"
).load()


# Chunk
chunks = TextChunker().split_documents(documents)


# Embedding model
embedding_model = EmbeddingModel().get_model()


# Vector DB
vector_db = FAISSVectorStore(embedding_model).create_index(chunks)


# Pipeline
pipeline = RAGPipeline(vector_db)
question = input("Ask a question: ")
answer, docs = pipeline.ask(question)


print("\nAnswer:\n")
print(answer)
print("\nSources:")
for doc in docs:
    print(doc.metadata)
