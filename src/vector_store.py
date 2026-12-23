from langchain_chroma import Chroma

from src.embeddings import get_embedding_model


VECTORSTORE_PATH = "vectorstore"


def get_vectorstore(collection_name):
    return Chroma(
        collection_name = collection_name,
        embedding_function = get_embedding_model(),
        persist_directory = VECTORSTORE_PATH
    )


def add_documents_to_vectorstore(chunks, collection_name):
    get_vectorstore(collection_name).add_documents(chunks)


def search_documents(question, collection_name, k = 4):
    return get_vectorstore(collection_name).similarity_search(question, k = k)
