from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai.chat_models import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()

model = ChatOpenAI(model="gpt-4.1-nano")

user_input = [
    "Kanthraju won best student in my classs",
    "who won the best student award in my class",
]

response = model.batch(user_input)
# Print each response
for i, res in enumerate(response):
    print(f"Response {i + 1}:")
    print(res.content)
    print()
