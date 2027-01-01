import time, os, sys, subprocess as sp, psutil, signal, json, hashlib
from pathlib import Path as P
import reserved_driver as driver

name, end = sys.argv[1:]
os.environ.update(WINDOW_LABEL=name, END=end)
base = P.cwd()
out = base / name


def check():
    x = driver.sample()
    driver.guard(x)
    return x


assert driver.idle(check())
assert json.load(open("state.json"))["group"] == "dual"
assert time.time() < int(end) - 1600
out.mkdir()
sp.run(
    [
        "sha256sum",
        "--quiet",
        "-c",
        "plan.sha256",
        "reserved.sha256",
        "study.sha256",
        "transfer01.sha256",
    ],
    check=True,
)
env = dict(
    os.environ,
    CUDA_VISIBLE_DEVICES=driver.uu[0],
    OMP_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="1",
    TF_NUM_INTRAOP_THREADS="2",
    TF_NUM_INTEROP_THREADS="1",
    PYTHONPATH=str(base.parent / "a2-02") + ":" + os.environ["PYTHONPATH"],
)
p = sp.Popen(
    [sys.executable, "-u", str(base / "transfer_driver.py"), str(out)],
    cwd=base.parent / "a2-02",
    env=env,
    start_new_session=True,
)
parent = psutil.Process(p.pid)
psutil.cpu_percent(percpu=True)
try:
    while p.poll() is None:
        x = check()
        cpu = psutil.cpu_percent(percpu=True)
        x.update(percpu=cpu, steal=psutil.cpu_times().steal)
        procs = {}
        for a in [parent] + parent.children(recursive=True):
            try:
                t = a.cpu_times()
                procs[a.pid] = [t.user + t.system, a.num_threads(), a.memory_info().rss]
            except psutil.NoSuchProcess:
                pass
        x["processes"] = procs
        driver.log(out / "resources.jsonl", x)
        time.sleep(0.45)
    assert p.returncode == 0, p.returncode
    assert len((out / "summary.jsonl").read_text().splitlines()) == 9
    with (out / "checksums").open("x") as f:
        for file in sorted(out.rglob("*")):
            if file.is_file() and file.name != "checksums":
                print(
                    hashlib.sha256(file.read_bytes()).hexdigest(),
                    " ",
                    file.relative_to(out),
                    sep="",
                    file=f,
                )
    sp.run(["sha256sum", "--quiet", "-c", "checksums"], cwd=out, check=True)
    (out / "verified").write_text("complete")
except BaseException:
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    time.sleep(3)
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    (out / "failed").touch()
    raise
