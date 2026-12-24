# NovaShop | Persian Customer Support Assistant

NovaShop is a fictional online store that sells phones and laptops. Customers can ask questions in Persian about shipping, returns, and refunds through a Gradio chat window.

The assistant searches the store’s policies before it writes an answer. This approach is called **Retrieval-Augmented Generation (RAG)**. Both the search model and the chat model run locally. You don’t need a paid API key.

## Example conversation

> **مشتری:** لپ‌تاپم پیکسل سوخته داره، می‌تونم مرجوعش کنم؟
>
> **دستیار:** اگر کارشناس تأیید کنه که پیکسل سوخته طبق معیار سازنده نقص کارخانه‌ای محسوب می‌شه، می‌تونی درخواست مرجوعی ثبت کنی. [3]
>
> **مشتری:** تا چند روز فرصت دارم؟
>
> **دستیار:** تا ۷ روز تقویمی بعد از تحویل لپ‌تاپ فرصت داری درخواستت رو ثبت کنی. [1]

In this shortened example, the customer asks “How much time do I have?” The assistant uses the earlier messages to understand that the customer wants to return a laptop.

The numbers refer to the passages found for each question. For example, `[1]` means the first passage found for that question. The chat shows the answer but does not list the passages separately.

## Run locally

Use Python 3.12, [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com/). Open a terminal in the project folder that contains `main.py` and `data/`.

### 1. Install the Python packages

If the project already lists its dependencies in `pyproject.toml`, run:

```bash
uv sync
```

If you only have the Python files and the policy files, run these commands instead:

```bash
uv init --bare --python 3.12
uv add gradio langchain-core langchain-community langchain-text-splitters langchain-huggingface langchain-chroma langchain-ollama sentence-transformers
```

### 2. Download the chat model

Make sure Ollama is running. If needed, run `ollama serve` in a separate terminal and leave it open. Download Gemma once:

```bash
ollama pull gemma4:e2b-it-q4_K_M
```

### 3. Start the chat

Check that `data/raw/` contains `laptop.md`, `mobile.md`, `refunds.md`, `returns.md`, and `shipping.md`. Then run:

```bash
uv run main.py
```

Open the local URL that Gradio prints in the terminal. Choose an example or type a question in Persian.

The first run may take longer because the app downloads the embedding model from Hugging Face and builds a search index in `chroma_db/`. Later runs reuse that folder.

### Update the policies

The app checks whether `chroma_db/` exists. It does not check whether the policy files have changed.

After you add, edit, or remove a policy file:

1. Stop the app with **Ctrl+C**.
2. Rename `chroma_db/` to an unused backup name, such as `chroma_db_old/`.
3. Run `uv run main.py` again. The app will build a new index from the current files.

## How it works

LangChain connects the following steps.

1. **Split the policies.** The app splits Markdown files by heading, then splits long sections into smaller passages. It keeps the file path, headings, and Persian half-spaces.
2. **Prepare the search index.** The model `intfloat/multilingual-e5-small` runs on the CPU. It turns each passage into a list of numbers called an embedding. Chroma saves the text and embeddings on disk.
3. **Understand the question.** The first question goes straight to search. For later questions, Gemma uses up to six recent messages to rewrite the question so it makes sense on its own.
4. **Search the policies.** Chroma finds up to three passages that are closest in meaning to the search question.
5. **Write the answer.** Gemma receives the original question, recent messages, and the passages. The prompt asks it to answer in Persian, cite the passages, and say when information is missing.

## Project structure

| File | Main responsibility |
| --- | --- |
| `main.py` | Starts the Gradio chat and connects the steps for each question. |
| `chunks.py` | Uses `HybridChunks` to read and split the policy files. |
| `embedding.py` | Uses `Embeddings` to build or open the Chroma index. |
| `retriver.py` | Uses `Retriever` to rewrite questions, search the index, and format the passages. |
| `send_to_llm.py` | Uses `SendtoLLM` to prepare the messages and get an answer from Gemma through Ollama. |

## Search results from the earlier version

These scores come from the single-file version. The modular version has not been tested here.

The test set had 20 Persian questions. Two had no answer in the policies, so the search scores cover the other 18. The index had 39 passages. A result counted as a match when both the file name and section title matched an expected source.

| Metric | Score | Meaning |
| --- | ---: | --- |
| Hit Rate@3 | 94.44% | For 17 of 18 questions, the top three results included at least one expected section. |
| Recall@3 | 85.19% | On average, the search found this share of the expected sections for each question. |
| MRR@3 | 0.8056 | The first match scored 1 in first place, 1/2 in second place, and 1/3 in third place. A miss scored 0. This is the average score. |

For all three questions that needed multiple sources, the search found only some of the expected sections. It missed all expected sections for one informal question about the original shipping fee.

These scores measure search quality on a small test set. A passage can come from the right section and still miss a key detail. The test did not measure answer accuracy or how the assistant handles questions with no answer in the policies.

## Limitations

- The assistant cannot access accounts, cancel orders, or issue refunds.
- The model can miss a condition or cite the wrong passage. Check important details in the policy files.
- If the assistant loses track of an earlier detail, include it again in your next question.
