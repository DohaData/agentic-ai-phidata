from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai.chat_models import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()


class Movie(BaseModel):
    title: str = Field(description="The title of the movie")
    director: str = Field(description="The director of the movie")
    year: int = Field(description="The release year of the movie")


model = ChatOpenAI(model="gpt-4.1-nano").with_structured_output(Movie)

template = PromptTemplate(
    template="""
You are a helpful assistant that answers the details about the movie which that the user asks.
Question: {question}
Context: {context}
Answer: """,
    input_variables=["question", "context"],
)

user_input = {
    "question": "What are the details about the movie inception.",
    "context": "The movie Inception is directed by Christopher Nolan and was released in 2010.",
}


chain = (
    template | model
)  # This creates a chain that first formats the prompt and then invokes the model

response = chain.invoke(user_input)
print(response)

# convert the response to json
response_json = response.model_dump_json(indent=2)
print(response_json)
