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
s = s.replace(
    "  conn.send(run(r))",
    """  if isinstance(r,tuple):
   profiler=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
   profiler.start()
   ops=0
   cores=r[1]
   continue
  result=run(r)
  if 'profiler' in globals() and profiler is not None:
   ops+=1
   if ops==4:
    torch.cuda.synchronize()
    profiler.stop()
    records=[(evt.name,evt.time_range.elapsed_us()) for evt in profiler.events() if 'memcpy' in evt.name.lower() and 'cuda' in str(evt.device_type).lower()]
    with (out/'transfer.jsonl').open('a') as f: print(json.dumps([cores,records]),file=f)
    profiler=None
  conn.send(result)""",
)
with open("transfer_worker.py", "x") as f:
    f.write(s)
with open("transfer_worker.sh", "x") as f:
    f.write(P("worker.sh").read_text().replace("worker.py", "transfer_worker.py"))
for p in P().glob("transfer_*.py"):
    compile(p.read_text(), str(p), "exec")
