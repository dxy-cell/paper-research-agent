# 一键启动前后端开发环境（在项目根目录执行）
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "1. 正在新窗口启动 FastAPI 后端 (http://127.0.0.1:8000)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$root\backend'; .\.venv\Scripts\python.exe main.py"
)

Write-Host "2. 正在新窗口启动 React + Vite 前端 (http://127.0.0.1:5173)..." -ForegroundColor Green
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$root\frontend'; npm run dev"
)

Write-Host "`n启动完成！请打开浏览器访问：" -ForegroundColor Yellow
Write-Host "  - 前端界面: http://127.0.0.1:5173"
Write-Host "  - 后端文档: http://127.0.0.1:8000/docs"
