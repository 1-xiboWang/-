@echo off
REM 启动交互式RAG问答系统
cd /d %~dp0

REM 检查Python是否安装
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ 错误: 未找到Python。请先安装Python。
    echo 推荐安装Python 3.9或更高版本。
    pause
    exit /b 1
)

REM 检查.env文件是否存在
if not exist .env (
    echo ⚠️ 警告: 未找到.env文件。
    echo 请将.env.example重命名为.env，并添加你的OpenAI API密钥。
    echo 按任意键继续使用简单模式...
    pause
    echo 正在启动简单模式RAG系统...
    python simple_rag.py
    pause
    exit /b 0
)

REM 启动交互式问答系统
echo 🚀 正在启动交互式RAG问答系统...
echo 请稍候，系统正在初始化...
python interactive_rag.py

REM 如果出现错误，提示用户尝试简单模式
if %errorlevel% neq 0 (
    echo ❌ 交互式模式启动失败。
    echo 正在尝试启动简单模式RAG系统...
    python simple_rag.py
)

pause