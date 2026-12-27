#!/bin/sh
# Installs microLLM and the llama.cpp build it was tested with, for the current user only.
#
#   curl -fsSL https://raw.githubusercontent.com/Anandharajan/microLLM/main/install.sh | sh
#
# It needs no root rights, Python or Git. It uses uv (https://github.com/astral-sh/uv), which
# brings its own Python if needed. To remove everything again:
#   uv tool uninstall microllm-planner
#   rm -r ~/.microllm

set -eu

main() {
    source="${MICROLLM_SOURCE:-https://github.com/Anandharajan/microLLM/archive/refs/heads/main.zip}"

    if ! command -v uv >/dev/null 2>&1; then
        if [ ! -x "$HOME/.local/bin/uv" ]; then
            echo "Installing uv ..."
            curl -fsSL https://github.com/astral-sh/uv/releases/latest/download/uv-installer.sh | sh
        fi
        PATH="$HOME/.local/bin:$PATH"
        export PATH
    fi

    echo "Installing microLLM ..."
    uv tool install --quiet --force --reinstall --refresh --python ">=3.10" "$source"
    uv tool update-shell --quiet || true
    microllm="$(uv tool dir --bin)/microllm"

    "$microllm" setup
    echo
    "$microllm" doctor
    echo
    echo "Done. Open a new terminal, then try:"
    echo "  microllm demo   compare llama.cpp's defaults with microLLM's settings (downloads a model)"
    echo "  microllm run    choose a model for this computer and chat with it"
}

main  # last, so that a partly downloaded script does nothing
