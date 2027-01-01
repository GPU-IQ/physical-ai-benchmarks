# Appended to the reviewed private simulator bootstrap. See delay.md.
def observe(obs, task):
    state = np.concatenate(
        [
            obs["robot0_eef_pos"],
            loop.quat2axisangle(obs["robot0_eef_quat"].copy()),
            obs["robot0_gripper_qpos"],
        ]
    )
    return dict(
        order=["agentview", "wrist"],
        agentview=obs["agentview_image"],
        wrist=obs["robot0_eye_in_hand_image"],
        state=state,
        task=task,
    )


def reset(env, i):
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    env.seed(7)
    env.reset()
    obs = env.set_init_state(suite.get_task_init_states(i)[5])
    for _ in range(10):
        obs, _, done, _ = env.step([0] * 6 + [-1])
        assert not done
    return obs


def predict(obs, task, env, ticks, grip, left):
    request = observe(obs, task)
    sim0 = float(env.sim.data.time)
    sent = time.monotonic_ns()
    conn.send(request)
    waited = 0
    done = False
    for _ in range(min(left, ticks)):
        obs, _, done, _ = env.step([0] * 6 + [grip])
        waited += 1
        if done:
            break
    elapsed = float(env.sim.data.time) - sim0
    assert abs(elapsed - 0.05 * waited) < 1e-6, (elapsed, waited)
    assert conn.poll(30)
    a, n, start, end = conn.recv()
    received = time.monotonic_ns()
    assert a.shape == n.shape == (8, 7) and np.isfinite(a).all() and np.isfinite(n).all()
    assert sent <= start <= end <= received
    meta = dict(
        sent=sent,
        start=start,
        end=end,
        received=received,
        sim0=sim0,
        elapsed=elapsed,
        waited=waited,
        state=request["state"].tolist(),
        actions=a.tolist(),
        normalized=n.tolist(),
    )
    return obs, done, a, meta


for i in range(10):
    env, task = loop.get_libero_env(suite.get_task(i), "openvla", resolution=256)
    try:
        assert env.env.control_freq == 20
        if i == 0:
            for t in (0, 1, 5):
                obs = reset(env, i)
                _, finished, a, m = predict(obs, task, env, t, -1, 220)
                assert not finished and m["waited"] == t
                if t == 0:
                    ref = a.copy()
                else:
                    assert np.allclose(ref, a, atol=0.0001, rtol=0)
                write("preflight", m)
            print("TIMING VERIFIED", flush=True)
        delays = [0, 5, 10, 20, 40, 80, 150, 250]
        random.Random(700 + i).shuffle(delays)
        initial = None
        for delay in delays:
            obs = reset(env, i)
            r = observe(obs, task)
            digest = hashlib.sha256(
                b"".join(r[k].tobytes() for k in ["agentview", "wrist", "state"])
            ).hexdigest()
            if initial is None:
                initial = digest
            assert digest == initial
            ticks = (delay + 49) // 50
            num = idle = chunks = 0
            done = False
            grip = -1
            while num < 220 and not done:
                obs, done, a, m = predict(obs, task, env, ticks, grip, 220 - num)
                num += m["waited"]
                idle += m["waited"]
                executed = 0
                for action in a:
                    if done or num >= 220:
                        break
                    grip = float(-np.sign(2 * float(action[6]) - 1))
                    obs, _, done, _ = env.step(action[:6].astype(float).tolist() + [grip])
                    num += 1
                    executed += 1
                write("requests", dict(m, task=i, delay=delay, chunk=chunks, executed=executed))
                chunks += 1
            write(
                "summary",
                dict(
                    task=i,
                    name=task,
                    seed=7,
                    init=5,
                    initial=digest,
                    delay=delay,
                    ticks=ticks,
                    steps=num,
                    idle=idle,
                    chunks=chunks,
                    success=bool(done),
                ),
            )
            print(i, delay, ticks, num, idle, done, flush=True)
    finally:
        env.close()
conn.send(None)
conn.close()
listener.close()
assert worker.wait(timeout=60) == 0
