@echo off
cd /d C:\Users\User\Downloads\arthur\modular
echo ==================================================
echo   TESTAR MODELO ao vivo (webcam)
echo ==================================================
echo   A camera abre e mostra, num painel lateral,
echo   a confianca do modelo para cada pose.
echo.
echo   Faca as poses na frente da camera:
echo      - sentado
echo      - em pe (bracos abaixados)
echo      - acenando (braco levantado)
echo.
echo   O melhor palpite fica destacado em VERDE.
echo   Aperte q para sair.
echo ==================================================
echo.
python testar.py
pause
