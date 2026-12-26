from microllm import hardware


def test_parse_gpus():
    text = "0, Quadro P1000, 4096, 4031, 573.22\n1, NVIDIA GeForce RTX 3060, 12288, 100, 573.22\n"
    a, b = hardware.parse_gpus(text)
    assert (a.name, a.total_mib, a.free_mib) == ("Quadro P1000", 4096, 4031)
    assert b.index == 1
    assert hardware.parse_gpus("0, X, [N/A], [N/A], 1\nerror") == []


def test_bandwidth_prefers_the_longest_name():
    assert hardware.gpu_bandwidth_gbps("Quadro P1000") == 80
    assert hardware.gpu_bandwidth_gbps("unknown card") == 200


def test_detect_without_nvidia_smi(monkeypatch):
    monkeypatch.setattr(hardware, "nvidia_smi", lambda: None)
    m = hardware.detect(measure_ram=False)
    assert m.gpu is None and m.ram_total_mib >= m.ram_free_mib > 0 and m.threads >= 1
