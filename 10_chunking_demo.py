"""Demo script for loading, parsing, and chunking a PDF document using LangChain."""

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders.parsers import PyPDFParser
from langchain_core.documents.base import Blob

load_dotenv()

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
# Print all chunks
for i, chunk in enumerate(chunks):
    print(f"Chunk {i + 1}:")
    print(chunk.page_content)
    print()
