"""Demo script for loading, parsing, and chunking a PDF document using LangChain."""

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders.parsers import PyPDFParser
from langchain_community.vectorstores import PGVector
from langchain_core.documents.base import Blob
from langchain_openai import OpenAIEmbeddings

load_dotenv()

CONNECTION = "postgresql+psycopg2://langchain:langchain@localhost:6024/langchain"

# Load a pdf document using langchain
blob = Blob.from_path("data/Agentic_AI_Resume.pdf")

parser = PyPDFParser()
documents = parser.parse(blob)
# Print the first document
print(documents[0].page_content)

# split the document into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=50, chunk_overlap=5, length_function=len
)
chunks = text_splitter.split_documents(documents)


model = OpenAIEmbeddings(model="text-embedding-3-small")
# create a vector store
vector_store = PGVector.from_documents(
    documents=chunks,
    embedding=model,
    connection_string=CONNECTION,
    collection_name="agentic_ai_resume",
)

# # display the vector store
# print("Vector Store:")
# print(vector_store)

# query the vector store
query = "What are the skills?"
results_with_scores = vector_store.similarity_search_with_score(query, k=3)

print("\nQuery Results:")
for result, score in results_with_scores:
    print(f"Content: {result.page_content}")
    print(f"Metadata: {result.metadata}")
    print(f"Score: {score}")
    print()
