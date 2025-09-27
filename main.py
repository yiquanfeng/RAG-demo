from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv("./.env")

client = OpenAI(
    base_url="https://api.siliconflow.cn",
    api_key=os.environ.get("OPENAI_API_KEY")
)

completion = client.chat.completions.create(
    model="moonshotai/Kimi-K2-Instruct-0905",
    messages=[
        { "role" : "system", "content": "You are a helpful assistant"},
        { "role" : "user", "content": "how are you?"}
    ],
    temperature=0.9
)

print(completion.choices[0].message.content)
