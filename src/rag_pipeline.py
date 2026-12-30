import os

from dotenv import load_dotenv
# from langchain_groq import ChatGroq

from langchain_groq import ChatGroq
from src.vector_store import search_documents


load_dotenv()


def get_llm():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Check your .env file.")

    llm = ChatGroq(
        model = "openai/gpt-oss-120b",
        temperature = 0,
        api_key = api_key
    )
    return llm



def generate_answer(question, collection_name, history, top_k = 4):

    # Use the previous question to help search follow-ups
    previous = [m["content"] for m in history if m["role"] == "user"]

    search_query = " ".join(previous[-1:] + [question])

    documents = search_documents(search_query, collection_name, k = top_k)

    if not documents:
        return "No relevant information was found.", []

    context = "\n\n".join(
        [
            f"Source: {doc.metadata.get('source', 'Unknown')}, "
            f"Page: {doc.metadata.get('page', 0) + 1}\n"
            f"{doc.page_content}"
            for doc in documents
        ]
    )

    chat = "\n".join(f"{m['role']}: {m['content']}" for m in history)

    prompt = f"""
    You are an AI document assistant.

    Answer the user's question using ONLY the
    information in the provided context.

    If the answer is not available in the context,
    clearly say that the information was not found
    in the uploaded documents.

    Do not invent facts.

    CONTEXT:
    {context}

    CHAT HISTORY (only to understand the question):
    {chat}

    QUESTION:
    {question}

    ANSWER:
    """

    response = get_llm().invoke(prompt)

    return response.content, documents
