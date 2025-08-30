import os
from langchain_openai import OpenAIEmbeddings  # 使用新版 OpenAIEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain.schema import Document  # 导入 Document 类

# 加载 .env 文件中的环境变量
load_dotenv()

# 检查环境变量是否正确设置
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print("❌ ERROR: 没有读取到 OPENAI_API_KEY，请检查 .env 文件位置和格式")
    print("请在 .env 文件中添加 OPENAI_API_KEY=your_api_key")


# 文档路径
file_paths = ["docs/doc1.txt", "docs/doc2.txt"]

# 确保docs目录存在
os.makedirs("docs", exist_ok=True)

# 为测试创建示例文档（如果不存在）
for i, file_path in enumerate(file_paths):
    if not os.path.exists(file_path):
        print(f"⚠️ 文件 {file_path} 不存在，创建示例文档...")
        with open(file_path, "w", encoding="utf-8") as f:
            if i == 0:
                f.write("LangChain 是一个用于构建大语言模型应用的框架。它提供了许多工具和组件，可以帮助开发者快速构建复杂的AI应用。LangChain支持与各种模型和数据源集成，包括OpenAI、Hugging Face等。\n\nRAG（检索增强生成）是LangChain中的一个重要功能，它允许模型在生成回答之前检索相关信息，从而提高回答的准确性和相关性。")
            else:
                f.write("Chroma是一个开源的向量数据库，用于存储和检索嵌入向量。它与LangChain集成良好，可以用于构建RAG系统。\n\n向量嵌入是将文本转换为数字表示的过程，这样计算机就可以理解和比较文本的语义相似性。OpenAI提供了强大的嵌入模型，可以用于各种NLP任务。")
        print(f"✅ 已创建示例文档: {file_path}")
    else:
        print(f"✅ 文件 {file_path} 存在！")

# 自定义的文档加载函数
def safe_load_documents(file_path):
    try:
        print(f"正在加载文件: {file_path}")
        # 使用 open 函数强制指定 utf-8 编码来读取文件
        with open(file_path, encoding='utf-8') as file:
            text = file.read()  # 读取文件内容
        # 将文件内容包装成 Document 对象，确保它有 page_content 属性
        return [Document(page_content=text)]
    except Exception as e:
        print(f"❌ 错误：加载文件 {file_path} 时出错，原因：{e}")
        return []

# 1️⃣ 加载文档
docs = []
for file_path in file_paths:
    docs.extend(safe_load_documents(file_path))

# 检查是否成功加载了文档
if not docs:
    print("❌ 没有加载到任何文档，程序无法继续运行")

# 如果加载了文档，继续执行RAG流程
if docs:
    print(f"✅ 成功加载了 {len(docs)} 个文档")
    
    # 2️⃣ 切分文档（将文档分割成小块）
    text_splitter = CharacterTextSplitter(chunk_size=300, chunk_overlap=50)  # 每个块最多300字符，重叠50字符
    chunks = text_splitter.split_documents(docs)  # 把文档拆成小块
    print(f"✅ 文档切分完成，得到 {len(chunks)} 个文本块")
    
    try:
        # 3️⃣ 创建向量存储
        embeddings = OpenAIEmbeddings()  # 使用 OpenAI 的嵌入
        vectordb = Chroma.from_documents(chunks, embeddings, collection_name="my_collection")  # 使用 Chroma 存储嵌入向量
        print("✅ 向量存储创建成功")
        
        # 4️⃣ 创建检索器（用来在向量数据库中进行检索）
        retriever = vectordb.as_retriever()
        print("✅ 检索器创建成功")
        
        try:
            # 5️⃣ 构建 RAG（将 LLM 与检索器结合）
            qa = RetrievalQA.from_chain_type(
                llm=ChatOpenAI(model="gpt-4o-mini", temperature=0),  # 使用 GPT 模型
                chain_type="stuff",  # "stuff" 表示将文本和模型结合在一起
                retriever=retriever,
            )
            print("✅ RAG 系统构建成功")
            
            # 6️⃣ 测试问答（问一些问题）
            queries = [
                "什么是 LangChain？",
                "RAG 的全称是什么？它有什么作用？",
                "什么是 Chroma？"
            ]
            
            for query in queries:
                print("\n问:", query)  # 打印问题
                result = qa.invoke(query)  # 运行检索并生成回答
                print("答:", result)
                
        except Exception as e:
            print(f"❌ 构建或使用 RAG 系统时出错: {e}")
            print("提示：如果是API配额问题，请确保你的OpenAI账户有足够的额度")
            print("你可以尝试使用其他开源模型替代，例如Hugging Face的模型")
            
    except Exception as e:
        print(f"❌ 创建向量存储时出错: {e}")
        print("提示：这可能是因为OpenAI API密钥无效或网络连接问题")