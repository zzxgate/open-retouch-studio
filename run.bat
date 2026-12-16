@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================
echo   Open Retouch Studio - 本地修图工坊
echo ============================================

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 python，请先安装 Python 3.10+ 并勾选 Add to PATH。
    pause
    exit /b 1
)

if not exist ".venv" (
    echo [1/4] 正在创建虚拟环境 .venv ...
    python -m venv .venv
)

call ".venv\Scripts\activate.bat"

echo [2/4] 正在安装依赖（首次运行需要几分钟）...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo [3/4] 检查人脸模型（首次需联网下载，约 1.1MB）...
python download_models.py
if errorlevel 1 (
    echo [提示] 模型预下载未完成，启动后会自动重试；也可跳过，程序将降级运行。
)

echo [4/4] 启动网页界面...
python app.py

pause
