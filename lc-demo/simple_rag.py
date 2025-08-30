#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
一个简单的RAG系统示例，使用Hugging Face的开源模型
"""
import os
from langchain_community.llms import HuggingFacePipeline
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.schema import Document
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# 1️⃣ 配置模型（使用开源模型，不需要API密钥）
print("🚀 正在初始化开源模型...")

try:
    # 使用较小的中文模型进行演示
    model_name = "gpt2"  # 轻量级模型，实际使用时可以更换为更大的模型
    
    # 初始化嵌入模型
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    print("✅ 嵌入模型初始化成功")
    
    # 初始化语言模型（如果本地没有模型，会自动下载）
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    # 创建文本生成pipeline
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=100,
        temperature=0.7
    )
    
    llm = HuggingFacePipeline(pipeline=pipe)
    print("✅ 语言模型初始化成功")
    
except Exception as e:
    print(f"❌ 模型初始化失败: {e}")
    print("提示：这可能是因为网络问题或内存不足。如果网络受限，可以尝试使用本地已有的模型。")
    # 使用一个简单的模拟模型作为备选
    class SimpleMockLLM:
        def __call__(self, prompt, **kwargs):
            return f"这是一个示例回答。由于无法加载模型，这里返回模拟结果。\n\n问题：{prompt}\n\n相关信息：这是一个基于检索增强生成(RAG)的系统。"
    
    llm = SimpleMockLLM()
    embeddings = type('obj', (object,), {"embed_documents": lambda self, docs: [[0.1]*10]*len(docs), "embed_query": lambda self, query: [0.1]*10})
    print("⚠️ 使用模拟模型继续运行")

# 2️⃣ 准备示例文档
print("\n📚 正在准备示例文档...")

documents = [
    Document(page_content="LangChain 是一个用于构建大语言模型应用的框架。它提供了许多工具和组件，可以帮助开发者快速构建复杂的AI应用。LangChain支持与各种模型和数据源集成，包括OpenAI、Hugging Face等。"),
    Document(page_content="RAG（检索增强生成）是一种技术，它允许语言模型在生成回答之前检索相关信息，从而提高回答的准确性和相关性。RAG系统通常包括文档加载、文本分割、向量嵌入、向量存储和检索问答等组件。"),
    Document(page_content="FAISS是Facebook AI Research开发的一个高效的向量相似性搜索库，用于快速检索相似的向量。它可以用于构建RAG系统中的向量存储组件。"),
    Document(page_content="Hugging Face是一个开源AI平台，提供了大量预训练的语言模型和工具。使用Hugging Face的Transformers库，可以轻松加载和使用这些模型。")
]

print(f"✅ 成功加载了 {len(documents)} 个示例文档")

# 3️⃣ 切分文档
text_splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=20)
texts = text_splitter.split_documents(documents)
print(f"✅ 文档切分完成，得到 {len(texts)} 个文本块")

# 4️⃣ 创建向量存储
print("\n🔧 正在创建向量存储...")
try:
    # 使用FAISS作为向量存储
    db = FAISS.from_documents(texts, embeddings)
    print("✅ 向量存储创建成功")
    
    # 5️⃣ 创建检索器
    retriever = db.as_retriever(search_kwargs={"k": 2})
    print("✅ 检索器创建成功")
    
    # 6️⃣ 创建RAG链
    print("\n🤖 正在构建RAG系统...")
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )
    print("✅ RAG系统构建成功")
    
    # 7️⃣ 测试RAG系统
    print("\n💬 开始测试问答...")
    queries = [
        "什么是 LangChain？",
        "RAG 是什么？它有什么作用？",
        "FAISS 的用途是什么？"
    ]
    
    for query in queries:
        print(f"\n问: {query}")
        
        try:
            # 对于真实模型使用invoke，对于模拟模型直接调用
            if hasattr(qa_chain, 'invoke'):
                result = qa_chain.invoke(query)
                answer = result['result']
            else:
                # 对于模拟模型的简单处理
                answer = llm(f"基于以下信息回答问题：{query}\n相关信息：{texts[0].page_content}")
            
            print(f"答: {answer}")
            
        except Exception as e:
            print(f"❌ 回答生成失败: {e}")
            print("提示：如果使用的是真实模型，可能需要更多的计算资源或调整模型参数。")
            
except Exception as e:
    print(f"❌ 创建向量存储失败: {e}")
    print("提示：这可能是因为嵌入模型加载失败或内存不足。")

print("\n🎉 RAG系统演示结束！")
print("💡 提示：\n1. 如果你有OpenAI API密钥，可以使用rag_demo.py文件\n2. 可以在docs目录下添加自己的文档\n3. 详细使用说明请查看README.md文件")