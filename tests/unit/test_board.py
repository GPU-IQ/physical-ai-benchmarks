from gpuiq_bench.telemetry.board import BoardMonitor, sample

UUID = "GPU-aaaaaaaa-1111-2222-3333-444444444444"


def test_device_selection_and_null(tmp_path):
    def query(args, **kw):
        assert args[2] == UUID
        return "0,12,16353,97887,N/A,600,40"

    monitor = BoardMonitor(tmp_path, UUID, lambda u, r: sample(u, r, query))
    monitor.thread.start()
    counters = monitor.finish()["counters"]
    assert counters["gpu_pct"]["mean"] == 0
    assert counters["watts"]["peak"] is None
    assert counters["memory_busy_pct"]["peak"] == 12


def test_unavailable():
    def missing(*args, **kw):
        raise FileNotFoundError()

    assert sample(UUID, "demo", missing)["error"] == "FileNotFoundError"
    assert sample("", "demo", missing)["error"] == "ValueError"
