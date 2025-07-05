"""Module for loading and printing the content of a text document using LangChain."""

from dotenv import load_dotenv
from langchain.document_loaders import TextLoader

load_dotenv()

# Load the text document
loader = TextLoader("data/agentic_ai_overview.txt", encoding="utf-8")
documents = loader.load()

# Print the first document
print(documents[0].page_content)
