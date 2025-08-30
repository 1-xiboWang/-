# RAG 系统演示

这是一个基于 LangChain 和 OpenAI 的 RAG（检索增强生成）系统演示项目。

## 功能介绍

该系统可以：
- 加载本地文档（.txt格式）
- 将文档切分成小块并生成向量嵌入
- 使用 Chroma 向量数据库存储向量
- 基于检索到的相关文档生成回答

## 环境要求

- Python 3.9+（推荐 3.11）
- OpenAI API 密钥（需要有足够的配额）

## 安装步骤

1. 克隆或下载本项目
2. 创建虚拟环境（可选但推荐）：
   ```bash
   python -m venv .venv
   # Windows激活虚拟环境
   .\.venv\Scripts\activate
   # macOS/Linux激活虚拟环境
   source .venv/bin/activate
   ```
3. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```
4. 配置 OpenAI API 密钥：
   ```bash
   # 将 .env.example 重命名为 .env
   # 并填入你的 OpenAI API 密钥
   OPENAI_API_KEY=your_api_key_here
   ```

## 使用方法

运行 RAG 系统：
```bash
python rag_demo.py
```

## 项目结构

```
├── .env          # 存放 API 密钥等环境变量
├── .env.example  # 环境变量配置模板
├── app.py        # 简单的测试脚本
├── rag_demo.py   # 主要的 RAG 系统实现
├── docs/         # 存放文档的目录
│   ├── doc1.txt  # 示例文档1
│   └── doc2.txt  # 示例文档2
├── requirements.txt  # 项目依赖
└── README.md     # 项目说明文档
```

## 自定义文档

1. 在 `docs/` 目录下添加你的文本文件
2. 修改 `rag_demo.py` 中的 `file_paths` 列表，添加你的文件路径

## 常见问题

1. **OpenAI API 配额不足**
   - 错误信息：`Error code: 429 - You exceeded your current quota`
   - 解决方法：检查你的 OpenAI 账户是否有足够的额度，或考虑使用其他模型

2. **找不到 .env 文件**
   - 确保你已经将 `.env.example` 重命名为 `.env` 并填入了 API 密钥

3. **文档加载失败**
   - 检查文档的编码格式是否为 UTF-8
   - 确保文档路径正确

## 扩展建议

- 尝试使用其他向量数据库（如 Pinecone、Milvus 等）
- 集成更多类型的文档加载器（PDF、Word、Markdown 等）
- 添加 Web 界面以便更方便地交互
- 使用本地开源模型替代 OpenAI API

## 相关资源

- [LangChain 官方文档](https://python.langchain.com/docs/get_started/introduction)
- [OpenAI API 文档](https://platform.openai.com/docs/introduction)
- [Chroma 文档](https://docs.trychroma.com/)