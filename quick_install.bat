@echo off
rem AutoPainter Studio - Quick Install / Hizli Kurulum
rem Finds (or installs) Python, creates a private environment (.venv), installs the packages
rem and runs quick_install.py, which picks the right PyTorch for your graphics card.
setlocal EnableExtensions
cd /d "%~dp0"
title AutoPainter Studio - Quick Install / Hizli Kurulum

echo.
echo  ================================================================
echo    AutoPainter Studio - Quick Install  /  Hizli Kurulum
echo  ================================================================
echo.

rem ---- 1. must run from the extracted folder, not from inside the ZIP --------------------
if exist "app.py" if exist "quick_install.py" if exist "requirements.txt" goto :folder_ok
echo  [!] The program files were not found next to this file.
echo      Right-click the downloaded ZIP, choose "Extract All", open the extracted folder
echo      and run quick_install.bat from there.
echo.
echo      Program dosyalari bu dosyanin yaninda bulunamadi. ZIP dosyasina sag tiklayip
echo      "Tumunu ayikla" deyin, cikan klasoru acin ve quick_install.bat dosyasini oradan
echo      calistirin.
goto :fail
:folder_ok

rem ---- 2. OneDrive would try to sync the ~6 GB environment ---------------------------------
echo "%CD%" | findstr /i /c:"OneDrive" >nul
if errorlevel 1 goto :onedrive_ok
echo  [!] This folder is inside OneDrive. The installation adds about 6 GB that OneDrive
echo      would try to sync. Move the folder to a simple place such as C:\AutoPainter and
echo      run this file again.
echo      Bu klasor OneDrive icinde. Kurulum yaklasik 6 GB ekler ve OneDrive bunu
echo      senkronlamaya calisir. Klasoru C:\AutoPainter gibi bir yere tasiyip bu dosyayi
echo      yeniden calistirin.
set "ANS="
set /p "ANS=     Continue anyway / Yine de devam? [y/N]: "
if /i not "%ANS%"=="y" goto :fail
:onedrive_ok

rem ---- 3. find a usable Python: 3.10 - 3.13, 64-bit, with tkinter -----------------------
set "PY="
call :try_python py -3.12
call :try_python py -3.13
call :try_python py -3.11
call :try_python py -3.10
call :try_python python
call :try_python "%LocalAppData%\Programs\Python\Python312\python.exe"
call :try_python "%LocalAppData%\Programs\Python\Python313\python.exe"
call :try_python "%LocalAppData%\Programs\Python\Python311\python.exe"
call :try_python "%LocalAppData%\Programs\Python\Python310\python.exe"
if defined PY goto :python_ok

echo  [!] Python 3.10 - 3.13 (64-bit) was not found.   Python 3.10 - 3.13 bulunamadi.
where winget >nul 2>&1
if errorlevel 1 goto :python_manual
echo.
echo      Python 3.12 can be installed automatically with winget (Windows Package Manager).
echo      Python 3.12, winget (Windows Paket Yoneticisi) ile otomatik kurulabilir.
set "ANS="
set /p "ANS=     Install Python 3.12 now / Simdi kurulsun mu? [Y/n]: "
if /i "%ANS%"=="n" goto :python_manual
echo.
winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
call :try_python "%LocalAppData%\Programs\Python\Python312\python.exe"
call :try_python "%ProgramFiles%\Python312\python.exe"
call :try_python py -3.12
if defined PY goto :python_ok
echo.
echo  [!] Python was installed, but this window cannot see it yet. Close this window and
echo      double-click quick_install.bat again.
echo      Python kuruldu ama bu pencere henuz goremiyor. Pencereyi kapatip quick_install.bat
echo      dosyasina yeniden cift tiklayin.
goto :fail

:python_manual
echo.
echo      Install Python 3.12 from https://www.python.org/downloads/ and tick the box
echo      "Add python.exe to PATH". Then double-click quick_install.bat again.
echo      Python 3.12 surumunu https://www.python.org/downloads/ adresinden kurun ve
echo      "Add python.exe to PATH" kutusunu isaretleyin. Sonra quick_install.bat dosyasina
echo      yeniden cift tiklayin.
start "" "https://www.python.org/downloads/"
goto :fail

:python_ok
echo  Python: %PY%
%PY% --version
echo.

rem ---- 4. private virtual environment (.venv) ----------------------------------------------
set "VENVPY=.venv\Scripts\python.exe"
if not exist "%VENVPY%" goto :make_venv
"%VENVPY%" -c "import sys" >nul 2>&1
if errorlevel 1 goto :remake_venv
goto :venv_ready

:remake_venv
echo  The existing .venv is broken - rebuilding it.   Mevcut .venv bozuk - yeniden kuruluyor.
%PY% -m venv --clear .venv
goto :venv_check

:make_venv
echo  Creating the private environment .venv ...   Ozel ortam .venv olusturuluyor ...
%PY% -m venv .venv

:venv_check
if errorlevel 1 goto :venv_failed
if not exist "%VENVPY%" goto :venv_failed

:venv_ready
"%VENVPY%" -c "import tkinter" >nul 2>&1
if errorlevel 1 goto :tk_failed

rem ---- 5. basic packages -------------------------------------------------------------------
echo.
echo  Installing the basic packages ...   Temel paketler kuruluyor ...
"%VENVPY%" -m pip install --upgrade pip --disable-pip-version-check -q
"%VENVPY%" -m pip install -r requirements.txt --disable-pip-version-check
if errorlevel 1 goto :fail

rem ---- 6. PyTorch for the GPU / AI engines, models, shortcut ---------------------------------
"%VENVPY%" quick_install.py %*
set "RC=%errorlevel%"
echo.
pause
exit /b %RC%

rem ---- helpers ------------------------------------------------------------------------------
:try_python
if defined PY exit /b 0
%* -c "import sys, tkinter; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) and sys.maxsize > 2**32 else 1)" >nul 2>&1
if not errorlevel 1 set "PY=%*"
exit /b 0

:venv_failed
echo.
echo  [!] The private environment could not be created.   Ozel ortam olusturulamadi.
goto :fail

:tk_failed
echo.
echo  [!] This Python has no tkinter (the window toolkit AutoPainter needs).
echo      Re-run the Python installer, choose Modify and tick "tcl/tk and IDLE".
echo      Bu Python'da tkinter yok. Python kurucusunu yeniden calistirip Modify secin ve
echo      "tcl/tk and IDLE" kutusunu isaretleyin.
goto :fail

:fail
echo.
echo  Quick Install stopped.   Kurulum durduruldu.
echo.
pause
exit /b 1
