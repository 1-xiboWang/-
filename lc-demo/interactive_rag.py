#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
交互式RAG问答系统
允许用户直接输入问题并获取基于文档的回答
"""
import os
import sys
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.schema import Document
from dotenv import load_dotenv

# 设置中文字体支持
import io
import sys
# 确保标准输出使用UTF-8编码
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

class InteractiveRAG:
    def __init__(self):
        self.qa_chain = None
        self.docs = []
        self.vectordb = None
        self.retriever = None
        self.load_env()
    
    def load_env(self):
        """加载环境变量"""
        print("🚀 正在初始化RAG系统...")
        load_dotenv()
        
        # 检查环境变量是否正确设置
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            print("❌ ERROR: 没有读取到 OPENAI_API_KEY，请检查 .env 文件位置和格式")
            print("请将 .env.example 重命名为 .env，并添加 OPENAI_API_KEY=your_api_key")
            print("\n如果没有OpenAI API密钥，你可以运行 simple_rag.py 使用开源模型")
            sys.exit(1)
        print("✅ 成功读取 OPENAI_API_KEY")
    
    def load_documents(self):
        """加载文档"""
        print("\n📚 正在加载文档...")
        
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
                        f.write("LangChain 是一个用于构建大语言模型应用的框架。它提供了许多工具和组件，可以帮助开发者快速构建复杂的AI应用。LangChain支持与各种模型和数据源集成，包括OpenAI、Hugging Face等。\n\nRAG（检索增强生成）是LangChain中的一个重要功能，它允许模型在生成回答之前检索相关信息，从而提高回答的准确性和相关性。\n\nLangChain的主要组件包括：文档加载器、文本分割器、嵌入模型、向量存储、检索器、语言模型和链等。")
                    else:
                        f.write("Chroma是一个开源的向量数据库，用于存储和检索嵌入向量。它与LangChain集成良好，可以用于构建RAG系统。\n\n向量嵌入是将文本转换为数字表示的过程，这样计算机就可以理解和比较文本的语义相似性。OpenAI提供了强大的嵌入模型，可以用于各种NLP任务。\n\n检索增强生成（RAG）的工作流程通常包括：加载文档、分割文本、生成向量、存储向量、检索相关文本、结合语言模型生成回答。")
                print(f"✅ 已创建示例文档: {file_path}")
            else:
                print(f"✅ 文件 {file_path} 存在！")
        
        # 加载文档内容
        for file_path in file_paths:
            try:
                print(f"正在加载文件: {file_path}")
                with open(file_path, encoding='utf-8') as file:
                    text = file.read()
                self.docs.append(Document(page_content=text))
            except Exception as e:
                print(f"❌ 加载文件 {file_path} 时出错: {e}")
        
        if not self.docs:
            print("❌ 没有加载到任何文档，无法继续运行")
            sys.exit(1)
        print(f"✅ 成功加载了 {len(self.docs)} 个文档")
    
    def setup_rag(self):
        """设置RAG系统"""
        print("\n🔧 正在设置RAG系统...")
        
        # 切分文档
        text_splitter = CharacterTextSplitter(chunk_size=300, chunk_overlap=50)
        chunks = text_splitter.split_documents(self.docs)
        print(f"✅ 文档切分完成，得到 {len(chunks)} 个文本块")
        
        try:
            # 创建向量存储
            embeddings = OpenAIEmbeddings()
            self.vectordb = Chroma.from_documents(chunks, embeddings, collection_name="interactive_rag")
            print("✅ 向量存储创建成功")
            
            # 创建检索器
            self.retriever = self.vectordb.as_retriever(search_kwargs={"k": 2})
            print("✅ 检索器创建成功")
            
            # 构建RAG链
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=ChatOpenAI(model="gpt-4o-mini", temperature=0),
                chain_type="stuff",
                retriever=self.retriever,
                return_source_documents=True
            )
            print("✅ RAG系统构建成功")
            
        except Exception as e:
            print(f"❌ 设置RAG系统时出错: {e}")
            print("提示：这可能是因为OpenAI API密钥无效或API配额不足")
            print("如果是API配额问题，可以尝试使用 simple_rag.py 中的开源模型")
            sys.exit(1)
    
    def run_interactive_mode(self):
        """运行交互式问答模式"""
        print("\n💬 交互式RAG问答系统已启动！")
        print("====================================")
        print("请输入你的问题（输入 'exit' 或 'quit' 退出）")
        print("输入 'help' 查看帮助信息")
        print("====================================")
        
        # 示例问题
        print("\n示例问题：")
        print("- 什么是 LangChain？")
        print("- RAG 的工作原理是什么？")
        print("- Chroma 是什么类型的数据库？")
        
        while True:
            try:
                # 获取用户输入
                user_input = input("\n你的问题: ")
                
                # 处理特殊命令
                if user_input.lower() in ['exit', 'quit', '退出']:
                    print("👋 感谢使用交互式RAG问答系统，再见！")
                    break
                elif user_input.lower() in ['help', '帮助', '?']:
                    self.show_help()
                    continue
                elif not user_input.strip():
                    print("⚠️ 请输入有效的问题")
                    continue
                
                # 处理用户问题
                print("🤔 正在思考中...")
                result = self.qa_chain.invoke(user_input)
                
                # 显示回答
                print("\n💡 回答:")
                print(result['result'])
                
                # 可选：显示相关文档来源
                print("\n📄 相关文档:")
                for i, doc in enumerate(result['source_documents']):
                    print(f"[{i+1}] {doc.page_content[:100]}...")
                    
            except KeyboardInterrupt:
                print("\n👋 程序已中断，再见！")
                break
            except Exception as e:
                print(f"❌ 处理问题时出错: {e}")
                print("提示：这可能是网络问题或API调用限制，请稍后再试")
    
    def show_help(self):
        """显示帮助信息"""
        print("\n📋 帮助信息：")
        print("- 直接输入你的问题，系统会基于文档内容生成回答")
        print("- 输入 'exit' 或 'quit' 或 '退出' 可以退出程序")
        print("- 输入 'help' 或 '帮助' 或 '?' 可以查看此帮助信息")
        print("\n系统提示：")
        print("- 问题越具体，回答越准确")
        print("- 可以在 docs/ 目录下添加你自己的文档")
        print("- 如果遇到API配额问题，可以尝试使用 simple_rag.py")

if __name__ == "__main__":
    try:
        # 创建交互式RAG实例
        rag = InteractiveRAG()
        
        # 加载文档
        rag.load_documents()
        
        # 设置RAG系统
        rag.setup_rag()
        
        # 运行交互式问答
        rag.run_interactive_mode()
        
    except Exception as e:
        print(f"❌ 程序异常退出: {e}")
        print("如果问题持续存在，请尝试检查.env文件配置或运行simple_rag.py")