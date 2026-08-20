class Retriever:
    def __init__(self, vector_db):
        self.vector_db = vector_db
    def retrieve(self, query, k=3):
        results = self.vector_db.similarity_search(
            query=query,
            k=k
        )
        return results