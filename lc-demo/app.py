# app.py
from dotenv import load_dotenv
import os

# 1️⃣ 读取 .env
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

# 2️⃣ 测试 API Key 是否读取成功
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print("❌ ERROR: 没有读取到 OPENAI_API_KEY，请检查 .env 文件位置和格式")
    exit(1)
print("✅ 成功读取 OPENAI_API_KEY")

# 3️⃣ 测试依赖是否正常
try:
    from langchain_openai import ChatOpenAI
except ImportError:
    print("❌ ERROR: langchain_openai 未安装，请先 pip install langchain-openai")
    exit(1)
print("✅ langchain_openai 已安装")

# 4️⃣ 调用模型测试
try:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    resp = llm.invoke("你好，测试 LangChain 是否能输出")
    print("✅ 模型返回内容:", resp.content)
except Exception as e:
    print("❌ 模型调用失败:", e)