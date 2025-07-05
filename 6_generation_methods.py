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

user_inputs = [
    {
        "question": "What are the details about the movie inception.",
        "context": "The movie Inception is directed by Christopher Nolan and was released in 2010.",
    },
    {
        "question": "What are the details about the movie The Matrix.",
        "context": "The Matrix is a science fiction film directed by the Wachowskis, released in 1999.",
    },
    {
        "question": "What are the details about the movie Interstellar.",
        "context": "Interstellar is a science fiction film directed by Christopher Nolan, released in 2014.",
    },
]


chain = (
    template | model
)  # This creates a chain that first formats the prompt and then invokes the model

response = chain.batch(user_inputs)


# Print each response
for i, res in enumerate(response):
    print(f"Response {i + 1}:")
    print(res)
    print()
# Convert the response to JSON
response_json = [res.model_dump_json(indent=2) for res in response]
print("Responses in JSON format:")
for i, res_json in enumerate(response_json):
    print(f"Response {i + 1} JSON:")
    print(res_json)
    print()

print("Streaming responses:")

# streaming demo
for token in chain.stream(user_inputs[0]):
    print(token, end="", flush=True)  # Print each token as it is generated
print()  # New line after streaming is complete
