from pathlib import Path as P

s = (
    P("worker.py")
    .read_text()
    .replace(
        "    response=llm.encode",
        "    prep=time.monotonic_ns()\n    ev1.record()\n    response=llm.encode",
    )
    .replace(
        "    norm=response", "    ev2.record()\n    encoded=time.monotonic_ns()\n    norm=response"
    )
    .replace(
        "    return physical,norm,start,time.monotonic_ns()",
        "    ev2.synchronize()\n    return physical,norm,start,time.monotonic_ns(),prep,encoded,ev1.elapsed_time(ev2)",
    )
    .replace(
        "def run(r):",
        "ev1=torch.cuda.Event(enable_timing=True)\nev2=torch.cuda.Event(enable_timing=True)\ndef run(r):",
    )
)
assert "ev1.elapsed" in s and "prep=time" in s
with open("fleet_worker01.py", "x") as f:
    f.write(s)
with open("fleet_worker01.sh", "x") as f:
    f.write(P("worker.sh").read_text().replace("worker.py", "fleet_worker01.py"))
for p in P().glob("fleet_*01.py"):
    compile(p.read_text(), str(p), "exec")
