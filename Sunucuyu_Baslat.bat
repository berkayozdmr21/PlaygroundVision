@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Oyun Alani Izleme - TELEFON SUNUCUSU baslatiliyor...
echo (Kamera yoksa:  Sunucuyu_Baslat.bat --source video.mp4)
python server.py %*
if errorlevel 1 (
    echo.
    echo Sunucu bir hatayla kapandi. Yukaridaki mesaji kontrol et.
    pause
)
