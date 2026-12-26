import functools
import http.server
import threading

import pytest
from helpers import tiny

from microllm.gguf import (
    GGUFError,
    HTTPFile,
    load_local,
    read_header,
    split_names,
    summarize,
)


def test_dense_sizes_match_the_writer(tmp_path):
    sizes = tiny(tmp_path / "m.gguf")
    m = load_local(tmp_path / "m.gguf")
    assert (m.arch, m.n_layers, m.vocab, m.embed_dim) == ("llama", 4, 320, 64)
    assert m.weight_bytes == sum(sizes.values())
    assert m.layer_dense[2] == sum(v for k, v in sizes.items() if k.startswith("blk.2."))
    assert not m.is_moe
    # 2 KV heads of 16 values, for K and V, in each of 4 layers
    assert m.kv_values_per_token == 4 * 2 * (16 + 16)
    assert m.bits_per_weight == pytest.approx(32, rel=1e-3)


def test_moe_experts_are_separated(tmp_path):
    sizes = tiny(tmp_path / "m.gguf", experts=8, used=2)
    m = load_local(tmp_path / "m.gguf")
    assert m.is_moe and m.expert_fraction == 0.25
    assert sum(m.layer_expert) == sum(v for k, v in sizes.items() if "_exps" in k)
    assert m.max_expert_tensor == max(v for k, v in sizes.items() if "_exps" in k)


def test_only_attention_layers_store_kv(tmp_path):
    tiny(tmp_path / "m.gguf", attention={1, 3})
    m = load_local(tmp_path / "m.gguf")
    assert m.kv_values_per_token == 2 * 2 * 32 and m.recurrent


def test_tied_output_is_counted_on_the_gpu(tmp_path):
    sizes = tiny(tmp_path / "m.gguf", tied=True)
    assert load_local(tmp_path / "m.gguf").output >= sizes["token_embd.weight"]


def test_truncated_and_foreign_files_are_rejected(tmp_path):
    tiny(tmp_path / "m.gguf")
    data = (tmp_path / "m.gguf").read_bytes()
    (tmp_path / "cut.gguf").write_bytes(data[:500])
    (tmp_path / "half.gguf").write_bytes(data[: len(data) // 2])
    (tmp_path / "other.gguf").write_bytes(b"nope" + data)
    for name in ("cut", "half", "other"):
        with pytest.raises(GGUFError):
            load_local(tmp_path / f"{name}.gguf")


def test_split_names():
    assert split_names("a-00001-of-00003.gguf")[2] == "a-00003-of-00003.gguf"
    assert split_names("a.gguf") == ["a.gguf"]


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        data = open(self.translate_path(self.path), "rb").read()
        start, end = (int(x) for x in self.headers["Range"][6:].split("-"))
        part = data[start : end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{start + len(part) - 1}/{len(data)}")
        self.send_header("Content-Length", str(len(part)))
        self.end_headers()
        self.wfile.write(part)

    def log_message(self, *args):
        pass


def test_header_over_http_equals_local(tmp_path):
    tiny(tmp_path / "m.gguf", experts=8, used=2)
    handler = functools.partial(RangeHandler, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        f = HTTPFile(f"http://127.0.0.1:{server.server_port}/m.gguf", chunk=100)
        remote = summarize([read_header(f, f.size)], f.size, "m", "x")
    finally:
        server.shutdown()
    local = load_local(tmp_path / "m.gguf")
    local.source = "x"
    assert remote == local
