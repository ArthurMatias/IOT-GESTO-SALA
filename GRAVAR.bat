@echo off
cd /d C:\Users\User\Downloads\arthur\modular
echo ==================================================
echo   COLETA DE DADOS - postura
echo ==================================================
echo   Quando a janela da camera abrir, clique nela e:
echo      1 = sentado
echo      2 = em pe (bracos abaixados)
echo      3 = acenando (um braco levantado)
echo      q = salvar e sair
echo   Aperte cada tecla umas 40 vezes.
echo ==================================================
echo.
python coletar.py postura sentado em_pe acenando
echo.
echo ==================================================
echo   Coleta encerrada. Pode fechar esta janela.
echo ==================================================
pause
