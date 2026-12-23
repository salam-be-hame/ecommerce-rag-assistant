from chunks import HybridChunks
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


class Embeddings:
    def __init__(self):
        # Embedding Params
        self.embedding_params = {
            'model': "intfloat/multilingual-e5-small",
            'model_kwargs': {'device': 'cpu'},
            'encode_kwargs': {"normalize_embeddings": True, "prompt": "passage: "},
            'query_encode_kwargs': {"normalize_embeddings": True, "prompt": "query: "}
        }

        # Create VectorStore
        self.collection_name="novashop"
        self.persist_directory=Path("./chroma_db")



    def create_vectorstore(self, hybrid_chunks):
        embeddings_config = HuggingFaceEmbeddings(**self.embedding_params)
        vectorstore = Chroma.from_documents(documents=hybrid_chunks, embedding=embeddings_config, collection_name=self.collection_name, persist_directory=str(self.persist_directory))
        return vectorstore
        


    def connect_to_vectorstore(self):
        embeddings_config = HuggingFaceEmbeddings(**self.embedding_params)
        vectorstore = Chroma(collection_name=self.collection_name, embedding_function=embeddings_config, persist_directory=str(self.persist_directory))
        return vectorstore



    def run(self):
        if self.persist_directory.exists():
            vectorstore = self.connect_to_vectorstore()

        else:
            chunks = HybridChunks()
            hybrid_chunks = chunks.run()
            vectorstore = self.create_vectorstore(hybrid_chunks)
        return vectorstore