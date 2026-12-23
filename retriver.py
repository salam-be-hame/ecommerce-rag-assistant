from langchain_ollama import ChatOllama

class Retriever:
    def __init__(self):
        self.system_prompt_rewrite_question = """
You are a query rewriting assistant for a Persian RAG system.

Rewrite the latest user question into a self-contained
search query using the conversation history.

Rules:
- Resolve pronouns and implicit references using chat history.
- Include relevant products, issues, and actions mentioned earlier.
- Preserve the user's original intent and perspective.
- Do not answer the question.
- Do not invent information.
- If the question is already independent, return it unchanged.
- Return only the rewritten question in Persian.

Examples:

Conversation:
User: من یک گوشی خریدم که باتریش مشکل داره.
Assistant: می‌توانید درخواست مرجوعی ثبت کنید.
Latest question: تا چند روز فرصت دارم؟
Output: مهلت مرجوعی گوشی دارای مشکل باتری چند روز است؟

Conversation:
User: می‌خوام لپ‌تاپم رو مرجوع کنم.
Assistant: ابتدا باید درخواست مرجوعی ثبت کنید.
Latest question: هزینه پستش با کیه؟
Output: هزینه پست برای مرجوع کردن لپ‌تاپ بر عهده چه کسی است؟

Conversation:
User: شرایط خرید لپ‌تاپ چیست؟
Assistant: لطفاً مدل موردنظر را مشخص کنید.
Latest question: هزینه ارسال موبایل چقدر است؟
Output: هزینه ارسال موبایل چقدر است؟
"""



    def rewrite_question(self, question, history):
        
        if not history.messages:
            return question

            
        last_6 = history.messages[-6:]
        
        messages = [
            {"role": "system", "content": self.system_prompt_rewrite_question},
            *last_6,
            {"role": "user", "content": question}
        ]

        client_rewrite_q = ChatOllama(model='gemma4:e2b-it-q4_K_M', temperature=0)
        response = client_rewrite_q.invoke(messages)
        rewrite_q = response.content.strip()

        return rewrite_q


    def retriever(self, vectorstore, rewrite_q):

        retriver = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})
        results = retriver.invoke(rewrite_q)
        return results


    def format_context(self, results):
        contexts = []
        for i, result in enumerate(results, start=1):
            meta = result.metadata
            context = f"""
        Document {i}\n
        source: {meta.get('source', "Unknown")}\nsection: {meta.get('section', "Unknown")}\n\n
        content:\n{result.page_content}\n\n--\n
        """

            contexts.append(context)

        return ''.join(contexts)



