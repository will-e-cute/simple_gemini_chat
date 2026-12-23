@echo off
setlocal
chcp 65001 >nul

set "PROJECT_DIR=%~dp0"
set "VENV_DIR=%PROJECT_DIR%.venv\Scripts"
set "PYINSTALLER=%VENV_DIR%\pyinstaller.exe"
set "AUTO_PY_TO_EXE=%VENV_DIR%\auto-py-to-exe.exe"
set "SPLASH_IMG=%PROJECT_DIR%Splash.jpg"
set "WORK_DIR=%TEMP%\AI_Agent_Studio_build"
set "STAGE_DIST=%WORK_DIR%\dist"
set "FINAL_DIST=%PROJECT_DIR%dist"

set "NO_PAUSE=0"
set "GUI_MODE=0"
if /I "%~1"=="--no-pause" set "NO_PAUSE=1"
if /I "%~2"=="--no-pause" set "NO_PAUSE=1"
if /I "%~1"=="--gui" set "GUI_MODE=1"
if /I "%~2"=="--gui" set "GUI_MODE=1"

if not exist "%PYINSTALLER%" (
    echo [Erreur] PyInstaller / auto-py-to-exe introuvable dans "%VENV_DIR%".
    echo Installez les dependances avec : .venv\Scripts\pip install -r requirements-dev.txt
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

if not exist "%SPLASH_IMG%" (
    echo [Erreur] Image de splash introuvable : "%SPLASH_IMG%"
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

pushd "%PROJECT_DIR%"

if "%GUI_MODE%"=="1" goto :gui

echo ========================================================
echo  Construction de AI_Agent_Studio.exe - 1 fichier, sans console
echo  Splash screen : Splash.jpg
echo  Repertoire temporaire hors OneDrive : %WORK_DIR%
echo ========================================================
echo.

if exist "%WORK_DIR%" rd /s /q "%WORK_DIR%" 2>nul
mkdir "%WORK_DIR%" 2>nul

"%PYINSTALLER%" ^
    --noconfirm ^
    --clean ^
    --onefile ^
    --noconsole ^
    --name "AI_Agent_Studio" ^
    --workpath "%WORK_DIR%\work" ^
    --specpath "%WORK_DIR%" ^
    --distpath "%STAGE_DIST%" ^
    --paths "%PROJECT_DIR%." ^
    --splash "%SPLASH_IMG%" ^
    --add-data "%PROJECT_DIR%config\personas.example.json;config" ^
    "%PROJECT_DIR%main.py"

set "EXIT_CODE=%ERRORLEVEL%"
popd

echo.
if not "%EXIT_CODE%"=="0" (
    echo [Erreur] Echec de la generation - code %EXIT_CODE%.
    goto :done
)

if not exist "%FINAL_DIST%" mkdir "%FINAL_DIST%"
copy /Y "%STAGE_DIST%\AI_Agent_Studio.exe" "%FINAL_DIST%\AI_Agent_Studio.exe" >nul
if errorlevel 1 (
    set "EXIT_CODE=1"
    echo [Erreur] Impossible de copier AI_Agent_Studio.exe vers "%FINAL_DIST%".
    goto :done
)

echo [OK] Executable genere dans : "%FINAL_DIST%\AI_Agent_Studio.exe"
echo Note : Placez votre fichier .env et le dossier config\ a cote de l'exe.

:done
if "%NO_PAUSE%"=="0" pause
exit /b %EXIT_CODE%

:gui
echo Ouverture de l'interface auto-py-to-exe avec auto_py_to_exe_config.json...
"%AUTO_PY_TO_EXE%" -c "%PROJECT_DIR%auto_py_to_exe_config.json"
set "EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %EXIT_CODE%
