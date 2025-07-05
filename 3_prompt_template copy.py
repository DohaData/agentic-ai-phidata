from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai.chat_models import ChatOpenAI

load_dotenv()

model = ChatOpenAI(model="gpt-4.1-nano")

template = PromptTemplate(
    template="""
Answer the question based on the context provided.
If the question is not related to the context, answer with 'I don't know'.
Question: {question}
Context: {context}
Answer: """,
    input_variables=["question", "context"],
)


user_input = {
    "question": "What is the purpose of life? Eleborate.",
    "context": "The meaning of life is a philosophical question.",
}

chain = (
    template | model
)  # This creates a chain that first formats the prompt and then invokes the model

response = chain.invoke(user_input)
print(response.content)
