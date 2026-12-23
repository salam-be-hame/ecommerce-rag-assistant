from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter


class HybridChunks:
    def __init__(self):
        # Load Data
        self.load_data_params = {
            'path': './data/raw',
            'glob': '*.md',
            'loader_cls': TextLoader,
            'loader_kwargs': {'encoding': 'utf-8'}
        }

        # Markdown Splitter
        self.headers_to_split_on = [
            ("#", "title"),
            ("##", "section"),
            ("###", "subsection"),
        ]
        # Clean Data
        self.placeholder = "__ZWNJ__"
        self.zwnj = "\u200c"


        # Recursive Splitter
        self.Recursive_params = {'chunk_size': 500, 'chunk_overlap':100, 'length_function':len}


        
    def load_data(self):
        loader = DirectoryLoader(**self.load_data_params)
        documents = loader.load()
        return documents


    def markdown_splitter_clean(self, documents):
        markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=self.headers_to_split_on, strip_headers=False)

        markdown_chunks = []
        for document in documents:
            if self.placeholder in document.page_content:
                raise ValueError("Placeholder already exists in the document.")

            text = document.page_content.replace(self.zwnj, self.placeholder)
            splits = markdown_splitter.split_text(text)

            for chunk in splits:

                # Restore ZWNJ in page content
                chunk.page_content = chunk.page_content.replace(self.placeholder, self.zwnj)

                # Restore ZWNJ in metadata
                for key, value in chunk.metadata.items():
                    if isinstance(value, str):
                        chunk.metadata[key] = value.replace(self.placeholder, self.zwnj)

                # Preserve original metadata
                chunk.metadata.update(document.metadata)

                markdown_chunks.append(chunk)

        return markdown_chunks



    def recursive_splitter(self, markdown_chunks):
        recursive_splitter = RecursiveCharacterTextSplitter(**self.Recursive_params)
        hybrid_chunks = recursive_splitter.split_documents(markdown_chunks)
        return hybrid_chunks


    # Finally :)
    def run(self):
        documents = self.load_data()
        markdown_chunks_clean = self.markdown_splitter_clean(documents)
        hybrid_chunks = self.recursive_splitter(markdown_chunks_clean)
        return hybrid_chunks

            





        




