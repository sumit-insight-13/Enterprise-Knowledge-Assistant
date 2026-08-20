from retrieval.retriever import Retriever
from prompts.rag_prompt import PromptBuilder
from llm.openrouter import OpenRouterLLM


class RAGPipeline:
    def __init__(self, vector_db):
        # Initialize the retriever
        self.retriever = Retriever(vector_db)
        # Initialize the LLM
        self.llm = OpenRouterLLM()
    def ask(self, question):
        # Step 1: Retrieve the top 3 relevant documents
        documents = self.retriever.retrieve(
            question,
            k=3
        )
        # Step 2: Combine the retrieved text into one context
        context = "\n\n".join(
            doc.page_content
            for doc in documents
        )
        # Step 3: Create the prompt
        prompt = PromptBuilder.build(
            context,
            question
        )
        # Step 4: Generate the answer using the LLM
        answer = self.llm.generate(prompt)
        # Step 5: Return both the answer and source documents
        return answer, documents