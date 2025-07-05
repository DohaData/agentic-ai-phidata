from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders.parsers import PyPDFParser

# Load a pdf document using langchain
from langchain_core.documents.base import Blob

blob = Blob.from_path("data/Agentic_AI_Resume.pdf")

parser = PyPDFParser()
documents = parser.parse(blob)
# Print the first document
print(documents[0].page_content)
