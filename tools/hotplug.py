"""Hot-plug controller, one per instance (main = Qwen4-35B-A3B, unc = uncensored checkpoint).

Edit live/<inst>.json (write tmp + mv), nothing else:
  {"hot":  {scheduler keys of qwen38_sched: MAXSEQS, TADD_MS, DEC_FLOOR_TPS, KV_GUARD, ...},   -> applied in ~1 s, no restart
   "cold": {scripts/serve.sh env: GMU, PLE_OFFLOAD, MAXLEN, KVOFF_GIB, MAXSEQS (engine max_num_seqs), SPEC_SCHED, DET, ...},
   "drain_max_s": 1800}
A "cold" change = automatic drain-and-swap behind tools/hpx.py: new requests are HELD (not refused), in-flight ones
finish, the backend restarts with the new env, then the held requests go through. Restart fails -> the previous
cold config is relaunched (rollback). Drain longer than drain_max_s -> not applied, old instance keeps serving.
Result of every apply: live/<inst>.status.json; log: live/<inst>.log.   usage: hotplug.py main|unc
"""
import fcntl
import json
import os
import subprocess
import sys
import time
import urllib.request

INST = sys.argv[1]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE = f"{ROOT}/live"
# GPU: index or UUID (Q4_GPU_MAIN / Q4_GPU_UNC); public ports 8001/8002 -> loopback backends 18001/18002
DEF = {
    "main": {"gpu": os.environ.get("Q4_GPU_MAIN", "0"), "port": 8001, "backend": 18001,
             "hot": f"{LIVE}/sched_hot_main.json", "base": {}},
    "unc": {"gpu": os.environ.get("Q4_GPU_UNC", "1"), "port": 8002, "backend": 18002,
            "hot": f"{LIVE}/sched_hot_unc.json", "base": {"UNC": "1"}},
}[INST]
SPEC, STATUS, RUNNING, CTL = (f"{LIVE}/{INST}.json", f"{LIVE}/{INST}.status.json", f"{LIVE}/{INST}.running.json",
                              f"{LIVE}/{INST}.ctl.json")
os.environ.update(no_proxy="*", NO_PROXY="*")


def log(msg):
    line = f"{time.strftime('%m-%d %H:%M:%S')} [{INST}] {msg}"
    print(line, flush=True)
    with open(f"{LIVE}/{INST}.log", "a") as f:
        f.write(line + "\n")


def wjson(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def rjson(path, default=None):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return default


def get(url, t=3):
    try:
        with urllib.request.urlopen(url, timeout=t) as r:
            return r.status, r.read()
    except Exception:   # noqa: BLE001
        return 0, b""


def hpx():
    c, b = get(f"http://127.0.0.1:{DEF['port']}/hpx/status")
    return json.loads(b) if c == 200 else {}


def mem_avail_gib():
    return int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 2**20


def gpu_free_mib():
    out = subprocess.run(["nvidia-smi", f"--id={DEF['gpu']}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.strip() or 0)


def n_instance():
    out = subprocess.run(["pgrep", "-f", f"[v]llm serve .* --port {DEF['backend']}( |$)"], capture_output=True, text=True).stdout
    return len(out.split())


def apply_hot(hot):
    before = rjson(DEF["hot"] + ".status", {}).get("gen", -1)
    wjson(DEF["hot"], hot)
    for _ in range(40):   # the server polls only while stepping; an idle server applies on its next step
        time.sleep(0.25)
        s = rjson(DEF["hot"] + ".status", {})
        if s.get("gen", -1) != before:
            return s
    return {"ok": None, "note": "written; server idle, applies on next step"}


def launch(cold):
    """stop the instance, memory checks, launch with cold env behind the proxy; True when healthy."""
    lock = open(f"{LIVE}/.launch.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)   # first rule: model loads strictly one at a time across instances
    try:
        subprocess.run(["bash", f"{ROOT}/tools/stop.sh", str(DEF["backend"])], capture_output=True)
        time.sleep(3)
        if n_instance():
            log("stop failed: instance still running"); return False
        ple = 21 if str(cold.get("PLE_OFFLOAD", "0")) == "1" else 0
        tag = str(cold.get("QWEN4_PLE_SHARED", "") or "")
        if ple and tag and any(f.startswith(f"qwen4_ple_{tag}_") for f in os.listdir("/dev/shm")):
            ple = 0   # 12-07i: the shared PLE table is already resident (mapped by the other instance)
        pf = str(cold.get("QWEN4_PLE_FILE", "") or "")
        if ple and pf and os.path.exists(pf):
            ple = 0   # 12-07fp8: PLE rows live in a tmpfs file that is already resident (counted in Shmem, not again)
        need = 12 + ple + float(cold.get("KVOFF_GIB", 0) or 0)
        av = mem_avail_gib()
        if av < need + 16:
            log(f"memory math: MemAvailable {av:.0f} GiB < need {need:.0f} + 16 headroom -> not launching"); return False
        if gpu_free_mib() < DEF.get("gpu_min", 60000):
            log(f"GPU free {gpu_free_mib()} MiB < {DEF.get('gpu_min', 60000)} -> not launching"); return False
        env = dict(os.environ)
        env.update(DEF["base"])
        env.update({k: str(v) for k, v in cold.items()})
        env.update(PORT=str(DEF["backend"]), BIND="127.0.0.1", Q35_GPU=DEF["gpu"], QWEN38_SCHED_HOT=DEF["hot"])
        os.makedirs(f"{ROOT}/logs", exist_ok=True)
        lp = f"{ROOT}/logs/serve_{INST}_live.log"
        if os.path.exists(lp):   # 12-07: keep the previous launch's log (a failed launch's traceback survives the rollback)
            os.replace(lp, lp + ".prev")
        logf = open(lp, "w")
        cmd = ["bash", f"{ROOT}/scripts/serve.sh"]
        if os.environ.get("Q4_GUARD"):   # optional launcher prefix, e.g. a cgroup / one-model-at-a-time wrapper
            cmd = os.environ["Q4_GUARD"].split() + cmd
        subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < 1200:
            time.sleep(5)
            if get(f"http://127.0.0.1:{DEF['backend']}/health")[0] == 200:
                log(f"backend healthy after {time.time() - t0:.0f} s (MemAvailable {mem_avail_gib():.0f} GiB)"); return True
            if time.time() - t0 > 60 and not n_instance():
                log("backend process died during startup (see logs/serve_%s_live.log)" % INST); return False
        log("backend not healthy after 1200 s"); return False
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)


def apply_cold(new, old, drain_max):
    wjson(CTL, {"hold": True, "hold_max_s": 1800})
    t0 = time.time()
    while time.time() - t0 < drain_max:
        s = hpx()
        if s and s.get("inflight", 1) == 0:
            break
        time.sleep(1)
    else:
        wjson(CTL, {"hold": False, "hold_max_s": 1800})
        return {"ok": False, "error": f"drain > {drain_max} s, cold change NOT applied, old instance keeps serving"}
    log(f"drained in {time.time() - t0:.0f} s; restarting with cold {new}")
    ok = launch(new)
    res = {"ok": ok, "downtime_s": None}
    if ok:
        wjson(RUNNING, new)
    else:
        log(f"ROLLBACK to {old}")
        res["rollback_ok"] = launch(old) if old is not None else False
        res["error"] = "new cold config failed, rolled back"
    res["downtime_s"] = round(time.time() - t0, 1)
    wjson(CTL, {"hold": False, "hold_max_s": 1800})
    return res


def main():
    os.makedirs(LIVE, exist_ok=True)
    if not os.path.exists(CTL):
        wjson(CTL, {"hold": False, "hold_max_s": 1800})
    last_key, last_hot, rejected_cold = None, None, None
    log("controller up")
    down_since = None
    while True:
        time.sleep(1)
        # 12-07b crash recovery: backend down while not in a planned restart for > 45 s -> relaunch the running config
        running = rjson(RUNNING)
        if running is not None and not rjson(CTL, {}).get("hold"):
            if get(f"http://127.0.0.1:{DEF['backend']}/health")[0] == 200:
                down_since = None
            elif down_since is None:
                down_since = time.time()
            elif time.time() - down_since > 45:
                log("backend DOWN > 45 s outside a planned restart -> crash recovery relaunch")
                wjson(CTL, {"hold": True, "hold_max_s": 1800})
                ok = launch(running)
                wjson(CTL, {"hold": False, "hold_max_s": 1800})
                log(f"crash recovery -> ok={ok}")
                wjson(STATUS, {"t": time.time(), "crash_recovery": ok})
                down_since = None
                if ok:
                    last_hot = None   # re-apply hot values on the next spec poll
                    last_key = None
                continue
        try:
            s = os.stat(SPEC)
        except OSError:
            continue
        key = (s.st_mtime_ns, s.st_size)
        if key == last_key:
            continue
        last_key = key
        spec = rjson(SPEC)
        if not isinstance(spec, dict) or not isinstance(spec.get("hot", {}), dict) or not isinstance(spec.get("cold", {}), dict):
            log("spec unreadable / invalid JSON: ignored, nothing changed")
            wjson(STATUS, {"t": time.time(), "ok": False, "error": "invalid spec JSON"}); continue
        hot, cold = spec.get("hot", {}), {k: str(v) for k, v in spec.get("cold", {}).items()}
        running = rjson(RUNNING)
        out = {"t": time.time(), "spec_mtime": s.st_mtime}
        if running is None or cold != running:
            if cold == rejected_cold:
                out["cold"] = {"ok": False, "error": "same cold config already failed; change it to retry"}
            else:
                out["cold"] = apply_cold(cold, running, float(spec.get("drain_max_s", 1800)))
                rejected_cold = None if out["cold"]["ok"] else cold
            log(f"cold -> {out['cold']}")
        if hot != last_hot or out.get("cold", {}).get("ok"):
            out["hot"] = apply_hot(hot)
            last_hot = hot
            log(f"hot -> ok={out['hot'].get('ok')} gen={out['hot'].get('gen')} {out['hot'].get('error', '')}")
        wjson(STATUS, out)


if __name__ == "__main__":
    main()
