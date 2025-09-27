from openai import OpenAI
import os
from dotenv import load_dotenv
import tiktoken
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv("./.env")

client = OpenAI(
    base_url="https://api.siliconflow.cn/v1",
    api_key=os.environ.get("OPENAI_API_KEY")
)
emb = OpenAIEmbeddings(
    base_url="https://api.siliconflow.cn/v1",
    api_key=os.environ.get("OPENAI_API_KEY"),
    model="Qwen/Qwen3-Embedding-4B"
)

def talk(user_prompt:str)-> str:
    completion = client.chat.completions.create(
        model="moonshotai/Kimi-K2-Instruct-0905",
        messages=[
            { "role" : "system", "content": "You are a helpful assistant"},
            { "role" : "user", "content": user_prompt }
        ],
        temperature=0.9
    )
    return completion.choices[0].message.content

# encoding = tiktoken.get_encoding("cl100k_base") # the tokenizer name
# print(encoding.encode("this is a embedding test")) # the str to token process

# client.models.list()
# def embedding(input:str)->str:
#     embedding = client.embeddings.create(
#         model="BAAI/bge-m3",
#         input=input
#     )
#     return embedding.data[0].embedding

def process_md(path:str)->str:
    from langchain_community.document_loaders.markdown import UnstructuredMarkdownLoader
    loader = UnstructuredMarkdownLoader(path)
    md = loader.load()
    return md[0]
    print(f"the content is\n\n {md[0]}")

def process_pdf(path:str)->list:
    from langchain_community.document_loaders.pdf import PyMuPDFLoader
    loader = PyMuPDFLoader(path)
    pdf = loader.load()
    return pdf

# def setDatabase(path:str):
#     from langchain_community.document_loaders.pdf import PyMuPDFLoader
#     loader = PyMuPDFLoader(path)
#     texts = []
#     texts.extend()
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.document_loaders import UnstructuredMarkdownLoader
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter

# def clean_text(t: str) -> str:
#     # 典型页眉/页脚/页码样式，可按你的 PDF 调整正则
#     t = re.sub(r"\n?\s*第?\s*\d+\s*/\s*\d+\s*页?\s*\n?", "\n", t)   # 形如 “12/120 页”
#     t = re.sub(r"^\s*北京邮电大学.*?\n", "", t, flags=re.M)        # 页眉学校信息（示例）
#     t = re.sub(r"\s+", " ", t)                                     # 压缩空白
#     return t.strip()

# loader = PyMuPDFLoader("./docs/北京邮电大学电子工程学院2023级本科专业培养方案-暂定稿，以纸质版方案为准.pdf")
loader = UnstructuredMarkdownLoader("./docs/Pbot.md")
docs = loader.load()
# for d in docs:
#     d.page_content = clean_text(d.page_content)

# 中文优先级的分隔符（从“粒度大”到“粒度小”）
# separators = ["\n\n", "。", "！", "？", "；", "\n", "，", "、", " "]

splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=30
)

split_docs = splitter.split_documents(docs)

# embedding_test = embedding(texts)
persist_directory = './database'

vectordb = Chroma.from_documents(
    documents=split_docs,
    embedding=emb,
    persist_directory=persist_directory
)

question = "cloudflare"
sim_docs = vectordb.similarity_search(question,k=2)
# mmr = vectordb.max_marginal_relevance_search(question,k=3)
print(f"检索到的内容数：{len(sim_docs)}")
for i, sim_doc in enumerate(sim_docs):
    print(f"检索到的第{i}个内容: \n{sim_doc.page_content[:200]}", end="\n--------------\n")

# print(vectordb._collection.count())
# process_pdf("./docs/北京邮电大学电子工程学院2023级本科专业培养方案-暂定稿，以纸质版方案为准.pdf")
# process_md("./docs/Pbot.md")
# print(embedding.data[0].embedding)
# print(talk("introduce the ssh for me"))

