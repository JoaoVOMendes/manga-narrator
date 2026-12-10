@echo off
title Encerrar Manga Narrator Server
echo ===================================================
echo     ENCERRANDO O SERVIDOR EM SEGUNDO PLANO...
echo ===================================================

:: Finaliza APENAS o processo do servidor na porta 8000
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :8000 ^| findstr LISTENING') do (
    taskkill /F /PID %%a >nul 2>&1
)

echo.
echo [OK] O processo do servidor foi encerrado!
echo Seu navegador permanecera aberto normalmente.
echo.
ping 127.0.0.1 -n 3 >nul
exit
