from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai.chat_models import ChatOpenAI

load_dotenv()

model = ChatOpenAI(model="gpt-4.1-nano")

sys_message = SystemMessage(content="You are a second grade teacher.")

humain_message = HumanMessage(content="What is the purpose of life?")

response = model.invoke([sys_message, humain_message])
print(response.content)
