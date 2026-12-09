
from sentence_transformers import SentenceTransformer
import chromadb
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from Pdf_reader import process_pdf

load_dotenv()

pdf = input("Enter the path to the PDF file: ")
process_pdf(pdf)

question = input("Enter your question: ")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

question_embedding = embedding_model.encode([question])

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="pdf_documents")

results = collection.query(
    query_embeddings=question_embedding.tolist(),
    n_results=3
)

context = "\n".join(results["documents"][0])

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

prompt = f"""
You are a helpful assistant.
Answer using the following PDF context only.
If the answer is not present, say: Not found in PDF.

Context:
{context}

Question:
{question}
"""

response = llm.invoke(prompt)

print("\nAnswer:", response.content)
