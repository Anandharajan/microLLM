# Installs microLLM and the llama.cpp build it was tested with, for the current user only.
#
#   powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/Anandharajan/microLLM/main/install.ps1 | iex"
#
# It needs no administrator rights, Python or Git. It uses uv (https://github.com/astral-sh/uv),
# which brings its own Python if needed. To remove everything again:
#   uv tool uninstall microllm-planner
#   Remove-Item -Recurse "$HOME\.microllm"

& {
    $ErrorActionPreference = "Stop"
    $ProgressPreference = "SilentlyContinue"  # the progress bar makes downloads very slow
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072

    function Check($what) {
        if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)." }
    }

    $source = $env:MICROLLM_SOURCE
    if (-not $source) { $source = "https://github.com/Anandharajan/microLLM/archive/refs/heads/main.zip" }

    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        $local = Join-Path $HOME ".local\bin"
        if (-not (Test-Path (Join-Path $local "uv.exe"))) {
            Write-Host "Installing uv ..."
            Invoke-RestMethod https://github.com/astral-sh/uv/releases/latest/download/uv-installer.ps1 | Invoke-Expression
        }
        $env:Path = "$local;$env:Path"
    }

    Write-Host "Installing microLLM ..."
    uv tool install --quiet --force --reinstall --refresh --python ">=3.10" $source
    Check "Installing microLLM"
    uv tool update-shell --quiet
    $microllm = Join-Path (uv tool dir --bin) "microllm.exe"

    & $microllm setup
    Check "Installing llama.cpp"
    Write-Host ""
    & $microllm doctor
    Write-Host ""
    Write-Host "Done. Open a new terminal, then try:"
    Write-Host "  microllm demo   compare llama.cpp's defaults with microLLM's settings (downloads a model)"
    Write-Host "  microllm run    choose a model for this computer and chat with it"
}
