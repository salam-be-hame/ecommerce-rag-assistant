# NovaShop | Persian Customer Support Assistant

NovaShop is a fictional online store that sells phones and laptops. This Python project helps customers ask questions in Persian about shipping, returns, and refunds.

The assistant searches the store’s policy files before it answers. It uses the conversation to understand follow-up questions and shows numbered references so you can check the answer. This approach is called **Retrieval-Augmented Generation (RAG)**.

## Example conversation

A customer asks about a laptop with a dead pixel, then asks how long they have to request a return. The assistant uses the first question to understand the second one.

> **مشتری:** لپ‌تاپم پیکسل سوخته داره، می‌تونم مرجوعش کنم؟
>
> **دستیار:** اگر کارشناس تأیید کنه که پیکسل سوخته طبق معیار سازنده نقص کارخانه‌ای محسوب می‌شه، می‌تونی درخواست مرجوعی ثبت کنی. [3]
>
> **مشتری:** تا چند روز فرصت دارم؟
>
> **دستیار:** تا ۷ روز تقویمی بعد از تحویل لپ‌تاپ فرصت داری درخواستت رو ثبت کنی. [1]

This is a shortened example. Reference numbers start again for each answer. For example, `[1]` points to the first passage returned for that question.

## How it works

1. **Read the policies.** The app loads five Markdown files from `data/raw/`. It splits them by heading, then breaks long sections into smaller passages. It keeps the file name, section title, and Persian half-spaces.
2. **Build a search index.** The multilingual E5 model turns each passage into a list of numbers called an embedding. Chroma stores these embeddings and the original text on disk.
3. **Understand follow-up questions.** The app uses up to six recent messages to turn a short follow-up into a question that makes sense on its own.
4. **Find evidence.** Chroma searches for the three passages closest in meaning to the question.
5. **Write the answer.** Gemma runs locally through Ollama. It receives the original question, recent messages, and the three passages. The prompt asks it to answer in Persian, cite sources, and say when information is missing.

LangChain connects these steps. The app uses the `intfloat/multilingual-e5-small` embedding model on the CPU and the `gemma4:e2b-it-q4_K_M` chat model. It does not need a paid API key.

## Run locally

Use Python 3.12, [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com/). Run the commands from the project root, where `main.py` and the `data` folder are located.

### 1. Install the Python packages

If the repository includes a configured `pyproject.toml`, run:

```bash
uv sync
```

If you only have the script and the data files, create the project and add the packages:

```bash
uv init --bare --python 3.12
uv add langchain-openai langchain-core langchain-community langchain-text-splitters langchain-huggingface langchain-chroma sentence-transformers
```

### 2. Prepare the local model

Start Ollama. If it is not already running, use `ollama serve` in a separate terminal. Download the chat model once:

```bash
ollama pull gemma4:e2b-it-q4_K_M
```

The app connects to Ollama at `http://localhost:11434/v1`. The embedding model downloads from Hugging Face on first use.

### 3. Load the app and ask a question

Check that `data/raw/` contains `laptop.md`, `mobile.md`, `refunds.md`, `returns.md`, and `shipping.md`.

**Indexing note:** The single-file version calls `Chroma.from_documents()` when the script starts. Run it once with a fresh `chroma_db/` and keep the session open. Running the same indexing code again can add duplicate passages. For later sessions, skip loading and splitting the files and open the existing index with `Chroma(...)` instead of calling `Chroma.from_documents()` again.

```bash
uv run python -i main.py
```

The `-i` option keeps Python open after the script loads. At the Python prompt, try:

```python
result = generate_answer("لپ‌تاپم پیکسل سوخته داره، می‌تونم مرجوعش کنم؟", history, llm)
print(result["answer"])

follow_up = generate_answer("تا چند روز فرصت دارم؟", history, llm)
print(follow_up["rewritten_question"])
print(follow_up["answer"])
```

To check the references for the second answer:

```python
for number, doc in enumerate(follow_up["sources"], start=1):
    print(number, doc.metadata.get("source"), doc.metadata.get("section"))
    print(doc.page_content)
```

Use `history.clear()` to start a new conversation. Chat history is kept in memory and disappears when the session ends.

### Reuse the index after the first run

Keep the embedding model settings unchanged. For later runs, replace the line that calls `Chroma.from_documents()` in `main.py` with this block:

```python
vectorstore = Chroma(
    collection_name="novashop",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)
```

This opens the saved index without adding the documents again. If you edit the policies, build a fresh index before testing the new rules.

## Retrieval results

The evaluation set contained 20 Persian questions. I used 18 questions with known answers to test search quality. The other two had no answer in the policies, so I left them out of the search metrics.

The index contained 39 passages. For each question, I checked whether the top three results matched the expected **file name and section title**.

| Metric | Result | What it measures |
| --- | ---: | --- |
| Hit Rate@3 | 94.44% | At least one expected section appeared for 17 of 18 questions. |
| Recall@3 | 85.19% | The average share of expected sections found per question. |
| MRR@3 | 0.8056 | How early the first relevant result appeared. Ranks 1, 2, and 3 score 1, 1/2, and 1/3. A miss scores 0. |

All three questions that needed multiple sources had only partial matches. One informal question about the original shipping fee had no matching section in the top three.

These scores measure search quality on a small test set. A matching section can still contain the wrong passage. The scores do not measure final answer accuracy or how well the assistant handles missing information.

## Scope and limitations

- The policies are fictional. The assistant cannot access customer accounts, cancel orders, or issue refunds.
- The model may miss a condition or include unrelated details. Check the cited passages for important answers.
- Older details can drop out of the six-message window. A follow-up may then need more context.
