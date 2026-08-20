class PromptBuilder:
    @staticmethod
    def build(context, question):
        prompt = f"""
        You are an Enterprise Knowledge Assistant.
        Answer ONLY using the provided context.
        If the answer cannot be found in the context, respond with:
        "I couldn't find this information in the uploaded documents."
        Context:
        {context}
        Question:
        {question}
        Answer:
        """
        return prompt