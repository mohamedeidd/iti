from langchain.tools import tool
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

@tool 
def retrive_data(question : str) -> str:
    '''this tool is used to get the data from the database that is related to the question of the user'''

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vector_store = Chroma(
    collection_name="Student_Agent",
    embedding_function=embeddings,
    persist_directory="./chroma_db_v1")

    results = vector_store.similarity_search(question, k=4)

    if not results:
        return "No relevant information found in the database."

    # Format the Document objects into a single string for the LLM
    formatted_chunks = []
    for i, doc in enumerate(results, 1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "N/A")
        formatted_chunks.append(f"[Chunk {i} | Source: {source}, Page: {page}]\n{doc.page_content}")

    return "\n\n---\n\n".join(formatted_chunks)


@tool
def calc_gpa(grade_points: list[float], credits: list[float]) -> str:
    """this tool is used to Calculate GPA on a 4.0 scale: Sum of (course grade points * course credits) / Total attempted credits."""
    
    total_points = sum(g * c for g, c in zip(grade_points, credits))
    total_credits = sum(credits)
    
    return f"GPA: {total_points / total_credits:.2f}"

    