from langchain_community.vectorstores import FAISS

class FAISSVectorStore:
    def __init__(self, embedding_model):
        self.embedding_model = embedding_model
    def create_index(self, chunks):
        vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=self.embedding_model
        )
        return vectorstore
    def save_index(self, vectorstore, path="database/faiss_index"):
        vectorstore.save_local(path)
    def load_index(self, path="database/faiss_index"):
        return FAISS.load_local(
            path,
            self.embedding_model,
            allow_dangerous_deserialization=True
        )