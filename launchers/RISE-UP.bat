@echo off
rem RISE UP for Windows: double-click this file to open the RISE UP dashboard.
rem
rem The first time, it installs what RISE UP needs; after that it only opens the dashboard.
rem In order, it:
rem   1. checks that this PC can run RISE UP: a 64-bit Intel or AMD processor;
rem   2. the first time, downloads uv (Astral's installer for Python packages, the version
rem      pinned below) into %LOCALAPPDATA%\RISEUP, without administrator rights and without
rem      changing your PATH;
rem   3. the first time (and after an update), uses uv to install Python 3.14, this release of
rem      RISE UP and the exact releases of the packages it was tested with into the same folder
rem      (about 3 GB, a few minutes);
rem   4. opens the dashboard in your browser. It runs on this computer only, and your data stay
rem      on it.
rem
rem Keep this window open while you use RISE UP; closing it stops RISE UP. To remove RISE UP,
rem delete %LOCALAPPDATA%\RISEUP (and %USERPROFILE%\.riseup, where the dashboard keeps the
rem records of its runs).
rem
rem For testing a build that is not on PyPI yet, set RISEUP_SPEC to the requirement to install,
rem for example: set "RISEUP_SPEC=riseup[dashboard] @ file:///C:/path/riseup-0.1.0a2-py3-none-any.whl"
rem
rem This file must keep Windows line endings (CRLF): cmd.exe misreads labels in a file without them.

setlocal EnableExtensions DisableDelayedExpansion

set "RISEUP_VERSION=0.1.0a2"
set "RISEUP_EXTRAS=dashboard,e4,eplus,models,xgboost,search,explain,foundation"
set "RISEUP_UV_VERSION=0.12.5"
set "RISEUP_PYTHON_VERSION=3.14"

title RISE UP %RISEUP_VERSION%
echo RISE UP %RISEUP_VERSION%
echo.

rem 1. This PC. PROCESSOR_ARCHITEW6432 is set when a 32-bit cmd.exe runs on a 64-bit Windows.
if /i "%PROCESSOR_ARCHITECTURE%"=="AMD64" goto :pc_ok
if /i "%PROCESSOR_ARCHITEW6432%"=="AMD64" goto :pc_ok
set "REASON=RISE UP could not start: this PC has a %PROCESSOR_ARCHITECTURE% processor. RISE UP's ready-built packages need a 64-bit Intel or AMD processor (x64)."
goto :stop
:pc_ok

if defined LOCALAPPDATA (set "RISEUP_DIR=%LOCALAPPDATA%\RISEUP") else (set "RISEUP_DIR=%USERPROFILE%\AppData\Local\RISEUP")
set "RISEUP_UV=%RISEUP_DIR%\bin\uv.exe"
set "RISEUP_PINS_NAME=pins-%RISEUP_VERSION%.txt"
set "RISEUP_PINS=%RISEUP_DIR%\%RISEUP_PINS_NAME%"
rem Each release has its own folder, named by its version and directly under RISE UP's, as
rem short as it can be: the deepest file (one of torch's licences) is about 200 characters below
rem it, and Windows refuses a path over 260 characters unless long paths are turned on.
set "RISEUP_TOOLS=%RISEUP_DIR%\%RISEUP_VERSION%"
set "RISEUP_DASHBOARD=%RISEUP_TOOLS%\bin\riseup-dashboard.exe"
set "RISEUP_MARKER=%RISEUP_TOOLS%\installed.txt"
if not defined RISEUP_SPEC set "RISEUP_SPEC=riseup[%RISEUP_EXTRAS%]==%RISEUP_VERSION%"

if not exist "%RISEUP_DIR%" mkdir "%RISEUP_DIR%"
if exist "%RISEUP_DIR%\" goto :dir_ok
set "REASON=RISE UP could not start: could not create the folder %RISEUP_DIR%."
goto :stop
:dir_ok

rem 2. uv, the pinned version, in RISE UP's own folder. UV_UNMANAGED_INSTALL installs into that
rem folder and leaves PATH alone; it is passed to PowerShell through the environment, so no
rem character in the folder's name needs quoting. UV_INSTALL_DIR and CARGO_DIST_FORCE_INSTALL_DIR,
rem which would take precedence, are cleared.
if not exist "%RISEUP_UV%" goto :get_uv
"%RISEUP_UV%" --version 2>nul | findstr /b /c:"uv %RISEUP_UV_VERSION% " >nul && goto :uv_ok
:get_uv
echo Downloading uv %RISEUP_UV_VERSION%...
set "UV_INSTALL_DIR="
set "CARGO_DIST_FORCE_INSTALL_DIR="
set "UV_UNMANAGED_INSTALL=%RISEUP_DIR%\bin"
powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/%RISEUP_UV_VERSION%/install.ps1 | iex"
set "UV_UNMANAGED_INSTALL="
"%RISEUP_UV%" --version 2>nul | findstr /b /c:"uv %RISEUP_UV_VERSION% " >nul && goto :uv_ok
set "REASON=RISE UP could not start: uv could not be downloaded. Check the internet connection, then double-click RISE-UP again. If PowerShell scripts are blocked on this PC by your organisation, ask its IT team."
goto :stop
:uv_ok

rem 3. Python and RISE UP, kept in the same folder: uv's download cache, its Python, the
rem installed RISE UP and matplotlib's font cache; no uv settings file is read from elsewhere
rem on this computer, and no Python command is added anywhere. The installed RISE UP's folder
rem goes first on PATH for this window only, so uv does not ask for it to be added for good.
set "UV_CACHE_DIR=%RISEUP_DIR%\cache"
set "UV_PYTHON_INSTALL_DIR=%RISEUP_DIR%\python"
set "UV_PYTHON_INSTALL_BIN=0"
set "UV_PYTHON_PREFERENCE=only-managed"
set "UV_TOOL_DIR=%RISEUP_TOOLS%"
set "UV_TOOL_BIN_DIR=%RISEUP_TOOLS%\bin"
set "UV_NO_CONFIG=1"
set "MPLCONFIGDIR=%RISEUP_DIR%\matplotlib"
set "PATH=%RISEUP_TOOLS%\bin;%PATH%"

rem The exact releases RISE UP was tested with (its uv.lock), as they apply to a 64-bit Windows
rem PC: every package is installed at these versions. Written by
rem the release tooling, never by hand.
> "%RISEUP_PINS%" (
echo absl-py==2.5.0
echo accelerate==1.15.0
echo aiohappyeyeballs==2.7.1
echo aiohttp==3.14.3
echo aiosignal==1.4.0
echo alembic==1.20.0
echo altair==6.2.2
echo annotated-doc==0.0.5
echo annotated-types==0.8.0
echo anyio==4.14.2
echo attrs==26.1.0
echo avro==1.12.2
echo captum==0.9.0
echo certifi==2026.7.22
echo charset-normalizer==3.5.1
echo chronos-forecasting==2.3.2
echo click==8.4.2
echo cloudpickle==3.1.2
echo colorama==0.4.6
echo colorcet==3.2.1
echo colorlog==6.12.0
echo contourpy==1.3.3
echo cycler==0.12.1
echo datasets==5.1.0
echo datashader==0.19.1
echo dill==0.4.1
echo einops==0.8.2
echo fastavro==1.12.2
echo filelock==3.32.3
echo fonttools==4.63.0
echo frozenlist==1.8.0
echo fsspec==2026.7.0
echo grpcio==1.83.0
echo h11==0.16.0
echo h5py==3.16.0
echo hf-xet==1.7.0
echo httpcore==1.0.9
echo httptools==0.8.0
echo httpx==0.28.1
echo huggingface-hub==1.33.0
echo idna==3.19
echo itsdangerous==2.2.0
echo jinja2==3.1.6
echo joblib==1.5.3
echo jsonschema==4.26.0
echo jsonschema-specifications==2025.9.1
echo kiwisolver==1.5.0
echo lightgbm==4.7.0
echo llvmlite==0.49.0
echo mako==1.4.3
echo mantis-tsfm==1.1.0
echo markdown==3.10.3
echo markdown-it-py==4.2.0
echo markupsafe==3.0.3
echo matplotlib==3.11.1
echo mdurl==0.1.2
echo mpmath==1.3.0
echo multidict==6.7.1
echo multipledispatch==1.0.0
echo multiprocess==0.70.19
echo narwhals==2.24.0
echo networkx==3.6.1
echo neurokit2==0.2.13
echo numba==0.67.0
echo numpy==2.5.2
echo opentelemetry-api==1.44.0
echo optuna==5.0.0
echo packaging==26.3
echo pandas==2.3.3
echo param==2.4.2
echo pillow==12.3.0
echo platformdirs==4.11.3
echo plotly==7.0.0
echo prettytable==3.18.0
echo propcache==0.5.2
echo protobuf==7.35.1
echo psutil==7.2.2
echo pyarrow==25.0.1
echo pyct==0.6.0
echo pydantic==2.13.4
echo pydantic-core==2.46.4
echo pydeck==0.9.3
echo pygments==2.21.0
echo pyparsing==3.3.2
echo python-dateutil==2.9.0.post0
echo python-multipart==0.0.32
echo pytz==2026.3.post1
echo pywavelets==1.9.0
echo pyyaml==6.0.3
echo referencing==0.37.0
echo regex==2026.9.29
echo requests==2.34.2
echo rich==15.0.0
echo rpds-py==2026.6.3
echo ruamel-yaml==0.19.1
echo safetensors==0.8.0
echo schedulefree==1.4.1
echo scikit-digital-health==0.17.15
echo scikit-learn==1.9.0
echo scipy==1.18.0
echo seaborn==0.13.2
echo sentry-sdk==2.68.0
echo setuptools==81.0.0
echo shap==0.54.1
echo shellingham==1.5.4
echo six==1.17.0
echo skops==0.16.0
echo slicer==0.0.8
echo sqlalchemy==2.1.4
echo starlette==1.6.0
echo streamlit==1.63.0
echo sympy==1.14.0
echo tensorboard==2.21.0
echo tensorboard-data-server==0.7.2
echo threadpoolctl==3.6.0
echo tokenizers==0.23.2
echo toml==0.10.2
echo toolz==1.1.0
echo torch==2.13.0
echo torchaudio==2.11.0
echo torchinfo==1.8.0
echo torchvision==0.28.0
echo tqdm==4.70.0
echo transformers==5.19.0
echo typer==0.27.2
echo typing-extensions==4.16.0
echo typing-inspection==0.4.4
echo tzdata==2026.3
echo urllib3==2.7.0
echo uvicorn==0.53.0
echo wandb==0.28.2
echo watchdog==6.0.0
echo wcwidth==0.8.2
echo websockets==16.1.1
echo werkzeug==3.1.8
echo xarray==2026.7.0
echo xgboost==3.4.1
echo xxhash==4.0.1
echo yarl==1.24.5
)
if exist "%RISEUP_PINS%" goto :pins_ok
set "REASON=RISE UP could not start: could not write %RISEUP_PINS%."
goto :stop
:pins_ok

rem uv runs from RISE UP's folder and is given the pins by their file name alone, because it
rem splits --constraints at spaces (it may list several files) and the folder's path may have one.
cd /d "%RISEUP_DIR%"

rem Installed once per release, each release in its own folder, so that an update which fails
rem (offline, say) leaves the release that works as it was, and that release's file still opens
rem it. The marker names the requirement installed, and is written only once the installed
rem dashboard runs; a missing or different marker installs again.
set "RISEUP_INSTALLED="
if exist "%RISEUP_MARKER%" set /p RISEUP_INSTALLED=<"%RISEUP_MARKER%"
if not exist "%RISEUP_DASHBOARD%" goto :install
if "%RISEUP_INSTALLED%"=="%RISEUP_SPEC%" goto :installed
:install
echo Installing RISE UP %RISEUP_VERSION% with Python %RISEUP_PYTHON_VERSION% (about 3 GB on disk). This takes a few
echo minutes, the first time and after an update.
echo.
if exist "%RISEUP_MARKER%" del "%RISEUP_MARKER%"
"%RISEUP_UV%" tool install --reinstall --python %RISEUP_PYTHON_VERSION% --constraints "%RISEUP_PINS_NAME%" "%RISEUP_SPEC%" || goto :install_failed
"%RISEUP_DASHBOARD%" --print-command >nul || goto :start_failed
> "%RISEUP_MARKER%" echo %RISEUP_SPEC%
:installed

rem 4. The dashboard, run directly: no uv, and no internet.
echo.
echo RISE UP is opening in your browser. Keep this window open while you use it;
echo close it to stop RISE UP.
echo.
"%RISEUP_DASHBOARD%"
if errorlevel 1 goto :dashboard_failed
endlocal
exit /b 0

:install_failed
set "REASON=RISE UP could not be installed. The lines above say why. If the internet connection dropped, double-click RISE-UP again: it carries on from where it stopped."
goto :stop

:start_failed
set "REASON=RISE UP was installed but does not start. The lines above say why."
goto :stop

:dashboard_failed
set "REASON=RISE UP stopped with an error. The lines above say what went wrong."

:stop
rem Delayed expansion here only, so that a folder name holding & or > is printed, not run.
setlocal EnableDelayedExpansion
echo.
echo !REASON!
echo.
pause
endlocal
endlocal
exit /b 1
