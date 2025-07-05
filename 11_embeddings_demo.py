"""Demo script for loading, parsing, and chunking a PDF document using LangChain."""

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders.parsers import PyPDFParser
from langchain_core.documents.base import Blob
from langchain_openai import OpenAIEmbeddings

load_dotenv()

model = OpenAIEmbeddings(model="text-embedding-3-small")

# Example text to embed
text = [
    "Artificial intelligence is transforming industries worldwide.",
    "Climate change poses significant challenges to global ecosystems.",
    "Renewable energy sources are crucial for a sustainable future.",
]

# Generate embeddings for the text
embeddings = model.embed_documents(text)
# Print the embeddings
for i, embedding in enumerate(embeddings):
    print(f"Embedding {i + 1}:")
    print(embedding[:10])  # Print the first 10 elements of the embedding vector
    print("-----")
    print(len(embedding))  # Print the length of the embedding vector
    print("-----")
    print()
