from langchain_huggingface import HuggingFaceEmbeddings

class EmbeddingModel:
    def __init__(self):
        self.embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    def get_model(self):
        return self.embedding_model

