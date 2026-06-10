@echo off
cd /d C:\Users\User\Downloads\arthur\modular
echo ==================================================
echo   BRIDGE  ESP32-CAM  ---  Chat de Postura
echo ==================================================
echo   Captura imagens do ESP32-CAM, classifica a pose
echo   (sentado / em pe / acenando) e envia o resultado
echo   com a confianca para o chat do ESP.
echo.
echo   Abra no navegador:  http://192.168.4.1
echo   Aperte  q  na janela de video para sair.
echo ==================================================
echo.
python bridge.py
echo.
echo Bridge encerrado.
pause
