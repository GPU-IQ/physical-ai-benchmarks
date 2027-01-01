from pathlib import Path as P

s = (
    P("worker.py")
    .read_text()
    .replace("max_num_seqs=1", "max_num_seqs=8,max_num_batched_tokens=8192")
)
s = (
    s[: s.index("    response=llm.encode")]
    + """    return prompt
def batch(rs):
    prompts=[run(r) for r in rs]
    responses=llm.encode(prompts,pooling_task='token_classify',pooling_params=PoolingParams(step_tag_id=c.ACTION_MARKER_TOKEN_ID),use_tqdm=False)
    return [decode([o]) for o in responses]
def decode(response):
"""
    + s[s.index("    norm=response") :]
)
s = s.replace("physical,norm,start,time.monotonic_ns()", "physical,norm").replace(
    "conn.send(run(r))", "conn.send(batch(r))"
)
with open("queue_worker01.py", "x") as f:
    f.write(s)
with open("queue_worker01.sh", "x") as f:
    f.write(P("worker.sh").read_text().replace("worker.py", "queue_worker01.py"))
for p in P().glob("queue_*01.py"):
    compile(p.read_text(), str(p), "exec")
