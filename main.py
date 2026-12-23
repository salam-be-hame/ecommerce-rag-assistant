from embedding import Embeddings
from retriver import Retriever
from send_to_llm import SendtoLLM
import gradio as gr
from langchain_core.chat_history import InMemoryChatMessageHistory


vectorstore = Embeddings().run()




def all(question, history):
    retrieve = Retriever()
    rewrite_q = retrieve.rewrite_question(question, history)
    results = retrieve.retriever(vectorstore, rewrite_q)
    format_result = retrieve.format_context(results)

    response = SendtoLLM().generate_answer(question, rewrite_q, results, format_result, history)

    return response





# user interface (gradio)
def chat(message, chat_history):
    history = InMemoryChatMessageHistory()

    for item in chat_history:
        content = item["content"]

        if isinstance(content, list):
            content = content[0]["text"]

        if item["role"] == "user":
            history.add_user_message(content)
        elif item["role"] == "assistant":
            history.add_ai_message(content)

    result = all(message, history)

    return result["answer"]


demo = gr.ChatInterface(
    fn=chat,
    title="NovaShop AI Assistant",
    description="دستیار هوشمند پشتیبانی فروشگاه نواشاپ",
    examples=[
        "شرایط مرجوعی موبایل چیست؟",
        "هزینه ارسال لپ‌تاپ چقدر است؟",
        "بازگشت وجه چند روز طول می‌کشد؟"
    ]
)

demo.launch()




# RAG Evaluation
### Retrieval Evaluation
#from rag_eval import evaluate_retrieval

#scores, details = evaluate_retrieval(vectorstore, k=3)