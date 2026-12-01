#!/bin/bash
# RISE UP for macOS: double-click this file to open the RISE UP dashboard.
#
# The first time, it installs what RISE UP needs; after that it only opens the dashboard.
# In order, it:
#   1. checks that this Mac can run RISE UP: Apple Silicon, macOS 26 or later;
#   2. the first time, downloads uv (Astral's installer for Python packages, the version
#      pinned below) into ~/Library/Application Support/RISEUP, without administrator rights
#      and without changing your shell's settings;
#   3. the first time (and after an update), uses uv to install Python 3.14, this release of
#      RISE UP and the exact releases of the packages it was tested with into the same folder
#      (about 3 GB, a few minutes);
#   4. opens the dashboard in your browser. It runs on this computer only, and your data stay
#      on it.
#
# Keep this window open while you use RISE UP; closing it stops RISE UP. To remove RISE UP,
# delete ~/Library/Application Support/RISEUP (and ~/.riseup, where the dashboard keeps the
# records of its runs).
#
# For testing a build that is not on PyPI yet, set RISEUP_SPEC to the requirement to install,
# for example: RISEUP_SPEC="riseup[dashboard] @ file:///path/to/riseup-0.1.0a1-py3-none-any.whl"

set -u

RISEUP_VERSION="0.1.0a1"
RISEUP_EXTRAS="dashboard,e4,eplus,models,xgboost,search,explain,foundation"
RISEUP_UV_VERSION="0.12.5"
RISEUP_PYTHON_VERSION="3.14"
MACOS_MIN_MAJOR=26

RISEUP_DIR="$HOME/Library/Application Support/RISEUP"
UV_BIN="$RISEUP_DIR/bin/uv"
PINS_NAME="pins-$RISEUP_VERSION.txt"
PINS="$RISEUP_DIR/$PINS_NAME"
TOOLS="$RISEUP_DIR/$RISEUP_VERSION"
DASHBOARD="$TOOLS/bin/riseup-dashboard"
MARKER="$TOOLS/installed.txt"
SPEC="${RISEUP_SPEC:-riseup[$RISEUP_EXTRAS]==$RISEUP_VERSION}"

stop() {
    printf '\n%s\n\n' "$1"
    read -r -p "Press Enter to close this window. " _
    exit 1
}

uv_is_pinned() {
    "$UV_BIN" --version 2>/dev/null | grep -q "^uv $RISEUP_UV_VERSION "
}

printf 'RISE UP %s\n\n' "$RISEUP_VERSION"

# 1. This Mac. hw.optional.arm64 is 1 on Apple Silicon even when Terminal runs under Rosetta,
# where `uname -m` would say x86_64.
if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" != "1" ]; then
    stop "RISE UP could not start: this Mac has an Intel processor. RISE UP's ready-built packages need Apple Silicon (M1 or later). On this Mac it can be installed from a terminal with C and Fortran compilers: see the README."
fi
macos_major="$(sw_vers -productVersion | cut -d. -f1)"
if [ "${macos_major:-0}" -lt "$MACOS_MIN_MAJOR" ]; then
    stop "RISE UP could not start: this Mac runs macOS $(sw_vers -productVersion). RISE UP's ready-built packages need macOS $MACOS_MIN_MAJOR or later: update macOS (Apple menu > System Settings > General > Software Update), then double-click RISE-UP again."
fi

mkdir -p "$RISEUP_DIR" || stop "RISE UP could not start: could not create the folder $RISEUP_DIR."

# 2. uv, the pinned version, in RISE UP's own folder. The installer is downloaded whole before
# it runs, so a failed download is reported as one. UV_UNMANAGED_INSTALL installs into that
# folder and leaves the shell's profile files alone; UV_INSTALL_DIR and
# CARGO_DIST_FORCE_INSTALL_DIR, which would take precedence, are cleared.
if ! uv_is_pinned; then
    printf 'Downloading uv %s...\n' "$RISEUP_UV_VERSION"
    installer="$(curl -LsSf "https://astral.sh/uv/$RISEUP_UV_VERSION/install.sh")" \
        || stop "RISE UP could not start: uv could not be downloaded. Check the internet connection, then double-click RISE-UP again."
    printf '%s\n' "$installer" \
        | env -u UV_INSTALL_DIR -u CARGO_DIST_FORCE_INSTALL_DIR \
            UV_UNMANAGED_INSTALL="$RISEUP_DIR/bin" UV_PRINT_QUIET=1 sh \
        || stop "RISE UP could not start: uv could not be installed in $RISEUP_DIR/bin."
    uv_is_pinned || stop "RISE UP could not start: uv $RISEUP_UV_VERSION was installed but does not run."
fi

# 3. Python and RISE UP, kept in the same folder: uv's download cache, its Python, the
# installed RISE UP and matplotlib's font cache; no uv settings file is read from elsewhere
# on this computer, and no Python command is added anywhere. The installed RISE UP's folder
# goes first on PATH for this window only, so uv does not ask for it to be added for good.
export UV_CACHE_DIR="$RISEUP_DIR/cache"
export UV_PYTHON_INSTALL_DIR="$RISEUP_DIR/python"
export UV_PYTHON_INSTALL_BIN=0
export UV_PYTHON_PREFERENCE="only-managed"
export UV_TOOL_DIR="$TOOLS"
export UV_TOOL_BIN_DIR="$TOOLS/bin"
export UV_NO_CONFIG=1
export MPLCONFIGDIR="$RISEUP_DIR/matplotlib"
export PATH="$UV_TOOL_BIN_DIR:$PATH"

# The exact releases RISE UP was tested with (its uv.lock), as they apply to an Apple Silicon
# Mac: every package is installed at these versions. Written by
# the release tooling, never by hand.
cat > "$PINS" <<'END_OF_PINS' || stop "RISE UP could not start: could not write $PINS."
absl-py==2.5.0
accelerate==1.15.0
aiohappyeyeballs==2.7.1
aiohttp==3.14.3
aiosignal==1.4.0
alembic==1.20.0
altair==6.2.2
annotated-doc==0.0.5
annotated-types==0.8.0
anyio==4.14.2
attrs==26.1.0
avro==1.12.2
captum==0.9.0
certifi==2026.7.22
charset-normalizer==3.5.1
chronos-forecasting==2.3.2
click==8.4.2
cloudpickle==3.1.2
colorcet==3.2.1
colorlog==6.12.0
contourpy==1.3.3
cycler==0.12.1
datasets==5.1.0
datashader==0.19.1
dill==0.4.1
einops==0.8.2
fastavro==1.12.2
filelock==3.32.3
fonttools==4.63.0
frozenlist==1.8.0
fsspec==2026.7.0
grpcio==1.83.0
h11==0.16.0
h5py==3.16.0
hf-xet==1.7.0
httpcore==1.0.9
httptools==0.8.0
httpx==0.28.1
huggingface-hub==1.33.0
idna==3.19
itsdangerous==2.2.0
jinja2==3.1.6
joblib==1.5.3
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
kiwisolver==1.5.0
lightgbm==4.7.0
llvmlite==0.49.0
mako==1.4.3
mantis-tsfm==1.1.0
markdown==3.10.3
markdown-it-py==4.2.0
markupsafe==3.0.3
matplotlib==3.11.1
mdurl==0.1.2
mpmath==1.3.0
multidict==6.7.1
multipledispatch==1.0.0
multiprocess==0.70.19
narwhals==2.24.0
networkx==3.6.1
neurokit2==0.2.13
numba==0.67.0
numpy==2.5.2
opentelemetry-api==1.44.0
optuna==5.0.0
packaging==26.3
pandas==2.3.3
param==2.4.2
pillow==12.3.0
platformdirs==4.11.3
plotly==7.0.0
prettytable==3.18.0
propcache==0.5.2
protobuf==7.35.1
psutil==7.2.2
pyarrow==25.0.1
pyct==0.6.0
pydantic==2.13.4
pydantic-core==2.46.4
pydeck==0.9.3
pygments==2.21.0
pyparsing==3.3.2
python-dateutil==2.9.0.post0
python-multipart==0.0.32
pytz==2026.3.post1
pywavelets==1.9.0
pyyaml==6.0.3
referencing==0.37.0
regex==2026.9.29
requests==2.34.2
rich==15.0.0
rpds-py==2026.6.3
ruamel-yaml==0.19.1
safetensors==0.8.0
schedulefree==1.4.1
scikit-digital-health==0.17.15
scikit-learn==1.9.0
scipy==1.18.0
seaborn==0.13.2
sentry-sdk==2.68.0
setuptools==81.0.0
shap==0.54.1
shellingham==1.5.4
six==1.17.0
skops==0.16.0
slicer==0.0.8
sqlalchemy==2.1.4
starlette==1.6.0
streamlit==1.63.0
sympy==1.14.0
tensorboard==2.21.0
tensorboard-data-server==0.7.2
threadpoolctl==3.6.0
tokenizers==0.23.2
toml==0.10.2
toolz==1.1.0
torch==2.13.0
torchaudio==2.11.0
torchinfo==1.8.0
torchvision==0.28.0
tqdm==4.70.0
transformers==5.19.0
typer==0.27.2
typing-extensions==4.16.0
typing-inspection==0.4.4
tzdata==2026.3
urllib3==2.7.0
uvicorn==0.53.0
wandb==0.28.2
wcwidth==0.8.2
websockets==16.1.1
werkzeug==3.1.8
xarray==2026.7.0
xgboost==3.4.1
xxhash==4.0.1
yarl==1.24.5
END_OF_PINS

# uv runs from RISE UP's folder and is given the pins by their file name alone, because it
# splits --constraints at spaces (it may list several files) and the folder's path has one.
cd "$RISEUP_DIR" || stop "RISE UP could not start: could not open the folder $RISEUP_DIR."

# Installed once per release, each release in its own folder, so that an update which fails
# (offline, say) leaves the release that works as it was, and that release's file still opens
# it. The marker names the requirement installed, and is written only once the installed
# dashboard runs; a missing or different marker installs again.
if [ "$(cat "$MARKER" 2>/dev/null)" != "$SPEC" ] || [ ! -x "$DASHBOARD" ]; then
    printf 'Installing RISE UP %s with Python %s (about 3 GB on disk). This takes a few\n' \
        "$RISEUP_VERSION" "$RISEUP_PYTHON_VERSION"
    printf 'minutes, the first time and after an update.\n\n'
    rm -f "$MARKER"
    "$UV_BIN" tool install --reinstall --python "$RISEUP_PYTHON_VERSION" \
        --constraints "$PINS_NAME" "$SPEC" \
        || stop "RISE UP could not be installed. The lines above say why. If the internet connection dropped, double-click RISE-UP again: it carries on from where it stopped."
    "$DASHBOARD" --print-command >/dev/null \
        || stop "RISE UP was installed but does not start. The lines above say why."
    printf '%s\n' "$SPEC" > "$MARKER"
fi

# 4. The dashboard, run directly: no uv, and no internet.
printf '\nRISE UP is opening in your browser. Keep this window open while you use it;\n'
printf 'close it to stop RISE UP.\n\n'
"$DASHBOARD"
status=$?
# 130 and 143: stopped with Ctrl-C or by closing the window, which is how it is meant to stop.
case "$status" in
    0 | 130 | 143) ;;
    *) stop "RISE UP stopped with an error (exit code $status). The lines above say what went wrong." ;;
esac
