@echo off
setlocal
chcp 65001 >nul

set "PROJECT_DIR=%~dp0"
set "VENV_DIR=%PROJECT_DIR%.venv\Scripts"
set "PYINSTALLER=%VENV_DIR%\pyinstaller.exe"
set "AUTO_PY_TO_EXE=%VENV_DIR%\auto-py-to-exe.exe"
set "SPLASH_IMG=%PROJECT_DIR%Splash.jpg"

if not exist "%PYINSTALLER%" (
    echo [Erreur] PyInstaller / auto-py-to-exe introuvable dans "%VENV_DIR%".
    echo Installez les dependances avec : .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

if not exist "%SPLASH_IMG%" (
    echo [Erreur] Image de splash introuvable : "%SPLASH_IMG%"
    pause
    exit /b 1
)

pushd "%PROJECT_DIR%"

if /I "%~1"=="--gui" goto :gui

echo ========================================================
echo  Construction de AI_Agent_Studio.exe (1 fichier, sans console)
echo  Splash screen : Splash.jpg
echo ========================================================
echo.

"%PYINSTALLER%" ^
    --noconfirm ^
    --clean ^
    --onefile ^
    --noconsole ^
    --name "AI_Agent_Studio" ^
    --splash "%SPLASH_IMG%" ^
    --add-data "config\personas.example.json;config" ^
    "main.py"

set "EXIT_CODE=%ERRORLEVEL%"
popd

echo.
if "%EXIT_CODE%"=="0" (
    echo [OK] Executable genere dans : "%PROJECT_DIR%dist\AI_Agent_Studio.exe"
    echo Note : Placez votre fichier .env et le dossier config\ a cote de l'exe.
) else (
    echo [Erreur] Echec de la generation (code %EXIT_CODE%).
)
pause
exit /b %EXIT_CODE%

:gui
echo Ouverture de l'interface auto-py-to-exe avec auto_py_to_exe_config.json...
"%AUTO_PY_TO_EXE%" -c "%PROJECT_DIR%auto_py_to_exe_config.json"
set "EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %EXIT_CODE%
