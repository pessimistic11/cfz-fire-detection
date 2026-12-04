@echo off
title 火灾视觉预警系统演示
if "%~1"=="__open" goto open

cd /d "C:\Users\34756\Desktop\人工智能挑战赛"

rem 已在运行则直接打开页面
netstat -ano | findstr :7860 | findstr LISTENING >nul 2>&1
if %errorlevel%==0 (
  echo 服务已在运行，正在打开页面 http://127.0.0.1:7860
  start "" http://127.0.0.1:7860
  timeout /t 3 >nul
  exit /b
)

echo 正在启动火灾视觉预警系统演示...
echo 页面将在服务就绪后自动打开；关闭本窗口即可停止服务。
start "" /min cmd /c ""%~f0" __open"
"F:\AI\school_demo_env_20260922\Scripts\python.exe" "scripts\school_selection\gradio_app.py" --server-name 127.0.0.1 --server-port 7860
pause
exit /b

:open
rem 轮询端口，服务就绪才打开页面，最多等约 60 秒
set /a n=0
:waitloop
timeout /t 2 /nobreak >nul
netstat -ano | findstr :7860 | findstr LISTENING >nul 2>&1
if %errorlevel%==0 goto openpage
set /a n+=1
if %n% lss 30 goto waitloop
exit /b
:openpage
start "" http://127.0.0.1:7860
exit /b
