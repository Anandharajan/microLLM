import hashlib
import io
import tarfile
import urllib.error
import zipfile

import pytest

from microllm import cli, engine, hardware, install, store


def gpu(driver):
    return hardware.GPU(0, "card", 4096, 4000, driver)


@pytest.mark.parametrize(
    "system, machine, card, capability, key",
    [
        ("Windows", "AMD64", gpu("573.22"), 6.1, "windows-x64-cuda12"),  # the test laptop
        ("Windows", "AMD64", gpu("591.10"), 6.1, "windows-x64-cuda12"),  # CUDA 13 dropped Pascal
        ("Windows", "AMD64", gpu("591.10"), 12.0, "windows-x64-cuda13"),
        ("Windows", "AMD64", gpu("591.10"), 0.0, "windows-x64-cuda12"),
        ("Windows", "AMD64", gpu("472.12"), 8.6, "windows-x64"),
        ("Windows", "AMD64", None, 0.0, "windows-x64"),
        ("Linux", "x86_64", gpu("580.65.06"), 8.9, "linux-x64-cuda13"),
        ("Linux", "aarch64", None, 0.0, "linux-arm64"),
        ("Darwin", "arm64", None, 0.0, "macos-arm64"),
    ],
)
def test_build_for_each_computer(system, machine, card, capability, key):
    assert install.choose(system, machine, card, capability) == key
    assert key in store._data("llama.json")["builds"]


def test_unsupported_computers_get_advice():
    for system, machine in (("Darwin", "x86_64"), ("FreeBSD", "amd64")):
        with pytest.raises(engine.EngineError, match="MICROLLM_LLAMA_DIR"):
            install.choose(system, machine, None, 0.0)


def archives():
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("llama-server", "program")
    t = io.BytesIO()
    with tarfile.open(fileobj=t, mode="w:gz") as f:
        info = tarfile.TarInfo("cudart/lib.so")
        info.size = 4
        f.addfile(info, io.BytesIO(b"cuda"))
    return {"a.zip": z.getvalue(), "b.tar.gz": t.getvalue()}


@pytest.fixture
def offline(tmp_path, monkeypatch):
    files = archives()
    entries = [
        {"name": n, "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
        for n, b in files.items()
    ]
    release = {"tag": "b1", "url": "https://x", "builds": {"linux-x64": entries}}
    monkeypatch.setenv("MICROLLM_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(install, "_data", lambda name: release)
    monkeypatch.setattr(install, "choose", lambda *a: "linux-x64")
    monkeypatch.setattr(install, "_check", lambda folder: None)
    monkeypatch.setattr(hardware, "gpus", lambda: [])
    monkeypatch.setattr(install.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        install.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(files[url[10:]])
    )
    return files


def test_install_joins_the_archives_and_replaces_an_old_one(offline, tmp_path):
    old = tmp_path / "home/llama.cpp"
    old.mkdir(parents=True)
    (old / "old").write_text("x")
    folder = install.install(say=lambda s: None)
    assert sorted(p.name for p in folder.iterdir()) == ["lib.so", "llama-server"]
    assert [p.name for p in (tmp_path / "home").iterdir()] == ["llama.cpp"]


def test_a_changed_download_is_refused_and_the_old_install_stays(offline, tmp_path):
    offline["b.tar.gz"] += b"!"
    old = tmp_path / "home/llama.cpp"
    old.mkdir(parents=True)
    said = []
    with pytest.raises(engine.EngineError, match="Could not download"):
        install.install(say=said.append)
    assert sum("checksum" in s for s in said) == 3
    assert [p.name for p in (tmp_path / "home").iterdir()] == ["llama.cpp"]


def test_no_network(offline, monkeypatch):
    def fail(url, timeout):
        raise urllib.error.URLError("no route")

    monkeypatch.setattr(install.urllib.request, "urlopen", fail)
    with pytest.raises(engine.EngineError, match="Could not download"):
        install.install(say=lambda s: None)


def test_setup_keeps_an_existing_llama_cpp(monkeypatch, capsys):
    monkeypatch.setattr(engine, "find", lambda tool: "/opt/llama-server")
    monkeypatch.setattr(install, "install", lambda cpu: pytest.fail("installed again"))
    assert cli.main(["setup"]) == 0
    assert "/opt/llama-server" in capsys.readouterr().out
