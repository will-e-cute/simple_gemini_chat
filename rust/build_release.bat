@echo off
setlocal
chcp 65001 >nul

set "RUST_DIR=%~dp0"
if "%CARGO_TARGET_DIR%"=="" (
    set "TARGET_DIR=%RUST_DIR%target"
) else (
    set "TARGET_DIR=%CARGO_TARGET_DIR%"
)
set "DIST_DIR=%RUST_DIR%dist"

set "NO_PAUSE=0"
if /I "%~1"=="--no-pause" set "NO_PAUSE=1"

where cargo >nul 2>&1
if errorlevel 1 (
    echo [Erreur] cargo introuvable dans PATH.
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

echo ========================================================
echo  Compilation Rust Release - AI_Agent_Studio.exe
echo ========================================================
echo.

pushd "%RUST_DIR%"
cargo build --release
set "EXIT_CODE=%ERRORLEVEL%"
popd

if not "%EXIT_CODE%"=="0" (
    echo [Erreur] Echec de la compilation Cargo - code %EXIT_CODE%.
    goto :done
)

if not exist "%DIST_DIR%" mkdir "%DIST_DIR%"
copy /Y "%TARGET_DIR%\release\ai_agent_studio.exe" "%DIST_DIR%\AI_Agent_Studio.exe" >nul
if errorlevel 1 (
    set "EXIT_CODE=1"
    echo [Erreur] Impossible de copier le binaire vers "%DIST_DIR%\AI_Agent_Studio.exe".
    goto :done
)

echo [OK] Executable genere dans : "%DIST_DIR%\AI_Agent_Studio.exe"
echo Note : Placez votre fichier .env et le dossier config\ a cote de l'exe (ou lancez depuis la racine du depot).

:done
if "%NO_PAUSE%"=="0" pause
exit /b %EXIT_CODE%
