@echo off
rem ものづくり白書 下調べアシスタントを起動する。
rem   start.bat           config.json の既定のLLM（Strata）で起動
rem   start.bat qwen36    Ollama の qwen3.6:35b-a3b（考える過程あり）で起動
rem   start.bat qwen36-fast  同じモデルで考える過程なし（速い）
chcp 65001 >nul
setlocal
cd /d "%~dp0"
if not "%~1"=="" set "RAG_LLM=%~1"

python -X utf8 tools\check_env.py
if errorlevel 1 (
  echo.
  echo 準備ができていません。上の案内を確認してください。
  pause
  exit /b 1
)

echo ブラウザで http://localhost:8501 を開きます。止めるときは、この窓で Ctrl+C を押してください。
python -X utf8 -m streamlit run app\app.py --server.port=8501 --browser.gatherUsageStats=false
