#!/bin/bash
# 启动交互式RAG问答系统

# 获取脚本所在目录
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# 检查Python是否安装
if ! command -v python3 &> /dev/null && ! command -v python &> /dev/null; then
    echo "❌ 错误: 未找到Python。请先安装Python。"
    echo "推荐安装Python 3.9或更高版本。"
    read -p "按回车键继续..." -n 1 -s
    exit 1
fi

# 选择可用的Python命令
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
else
    PYTHON_CMD="python"
fi

# 检查.env文件是否存在
if [ ! -f .env ]; then
    echo "⚠️ 警告: 未找到.env文件。"
    echo "请将.env.example重命名为.env，并添加你的OpenAI API密钥。"
    read -p "按回车键继续使用简单模式..." -n 1 -s
    echo -e "\n正在启动简单模式RAG系统..."
    $PYTHON_CMD simple_rag.py
    read -p "按回车键退出..." -n 1 -s
    exit 0
fi

# 启动交互式问答系统
echo -e "🚀 正在启动交互式RAG问答系统..."
echo "请稍候，系统正在初始化..."
$PYTHON_CMD interactive_rag.py

# 如果出现错误，提示用户尝试简单模式
if [ $? -ne 0 ]; then
    echo -e "\n❌ 交互式模式启动失败。"
    echo "正在尝试启动简单模式RAG系统..."
    $PYTHON_CMD simple_rag.py
fi

read -p "按回车键退出..." -n 1 -s