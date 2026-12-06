#!/usr/bin/env python3
"""Budget-capped Runpod burst for the JensUn LKF fine-tunes (arXiv 2509.02820), Runpod REST API v2.
Approved by the owner for this paper only, total < $10. Stdlib only. Never prints RUNPOD_API_KEY or
anything derived from it (not even its length).

    python launch.py --env-file ../../../.env --check     # read-only: auth, list pods, GPU catalog + plan
    python launch.py --env-file ../../../.env --bundle job.tgz --job 'bash job/pod_job.sh' --max-usd 9.0 --max-hours 4

Safety:
 1. ledger.json accumulates every pod's spend (rate x wall time since create, +3 min margin) and the
    billed total from GET /v2/billing/pods when available; launch refuses if ledger + worst case > --max-usd.
 2. A watchdog polls every 60 s and TERMINATES the pod (DELETE /v2/pods/{id}, never "stop": a stopped pod
    still bills disk) at the budget stop, at --max-hours, when the job writes /workspace/out/EXIT, on
    status ERROR, or on any exception / SIGINT / SIGTERM / SIGHUP.
 3. Termination is verified: GET /v2/pods/{id} must return 404 or status TERMINATED; otherwise retry,
    then POST /v2/pods/{id}/action {"action":"terminate"}. Only the pod this script created is touched.
 4. No `queue` is ever sent; a 202 (queued pod) is cancelled via DELETE /v2/queued-pods/{id}.
Errors are RFC 9457 problem objects; only title/status/detail/errors are shown.
"""
import argparse, json, os, signal, subprocess, sys, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

API = "https://api.runpod.io/v2"
HERE = Path(__file__).resolve().parent
LEDGER = HERE / "ledger.json"
# 3B full fine-tune with AdamW needs ~48 GB + activations -> 80 GB class. Tried in order (v2 has no fallback list).
GPU_PREF = ["NVIDIA A100-SXM4-80GB", "NVIDIA A100 80GB PCIe", "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "NVIDIA H100 PCIe", "NVIDIA H100 80GB HBM3"]
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
SSH_KEY = Path.home() / ".ssh" / "nr_runpod_ed25519"
MARGIN_H = 0.05
CLOUDS = ("COMMUNITY", "SECURE")


class ApiError(RuntimeError):
    def __init__(self, status, problem):
        self.status = status
        p = problem if isinstance(problem, dict) else {}
        super().__init__(f"HTTP {status}: {p.get('title', '')} - {p.get('detail', '')} {p.get('errors') or ''}".strip())


def load_key(env_file):
    if os.environ.get("RUNPOD_API_KEY"):
        return
    if env_file and Path(env_file).exists():
        for line in Path(env_file).read_text().splitlines():
            k, _, v = line.strip().removeprefix("export ").partition("=")
            if k.strip() == "RUNPOD_API_KEY":
                os.environ["RUNPOD_API_KEY"] = v.strip().strip('"').strip("'"); return
    sys.exit("RUNPOD_API_KEY not found (env or --env-file)")


def api(method, path, body=None, query=None, ok=(200, 201, 202, 204)):
    url = API + path + ("?" + urllib.parse.urlencode(query, doseq=True) if query else "")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"], "Content-Type": "application/json", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read(); return r.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as e:
        try:
            prob = json.loads(e.read() or b"{}")
        except Exception:
            prob = {}
        if e.code in ok:
            return e.code, prob
        raise ApiError(e.code, prob) from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"network error reaching {API}: {e.reason}") from None


def list_pods():
    pods, cur = [], None
    while True:
        _, d = api("GET", "/pods", query={"cursor": cur} if cur else None)
        pods += d.get("pods", [])
        pg = d.get("pagination") or {}
        if not pg.get("hasNextPage"): return pods
        cur = pg.get("nextCursor")


def get_pod(pid):
    try:
        return api("GET", f"/pods/{pid}")[1]
    except ApiError as e:
        if e.status == 404: return None
        raise


def catalog():
    return api("GET", "/catalog/gpus", query={"include": "AVAILABILITY", "product": "POD"})[1]["gpus"]


def candidates():
    by = {g["id"]: g for g in catalog()}
    out = []
    for gid in GPU_PREF:
        g = by.get(gid)
        if not g or g.get("availability") in (None, "NONE"): continue
        for cloud in CLOUDS:
            price = (g.get("price") or {}).get(cloud.lower())
            if g.get(cloud.lower()) and price and price > 0:
                out.append((gid, cloud, float(price), g.get("availability")))
    return out


def ledger():
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else {"budget_usd": 9.0, "spent_usd": 0.0, "pods": []}


def save_ledger(l):
    LEDGER.write_text(json.dumps(l, indent=2))


def terminate(pid):
    for i in range(8):
        try:
            if i < 5:
                api("DELETE", f"/pods/{pid}", ok=(200, 204, 404))
            else:
                api("POST", f"/pods/{pid}/action", {"action": "terminate"}, ok=(200, 204, 404))
        except Exception as e:
            print(f"terminate attempt {i}: {e}", flush=True)
        time.sleep(6)
        try:
            p = get_pod(pid)
        except Exception as e:
            print(f"verify attempt {i}: {e}", flush=True); continue
        if p is None or p.get("status") == "TERMINATED":
            print("pod terminated; verified (404/TERMINATED)", flush=True); return True
    print("!! TERMINATION NOT VERIFIED - check the Runpod console immediately", flush=True); return False


def billed(pid):
    try:
        _, d = api("GET", "/billing/pods", query={"podId": pid, "bucketSize": "hour", "lastN": 48})
        return float(((d or {}).get("metadata") or {}).get("totals", {}).get("totalAmount"))
    except Exception:
        return None


def ssh_cmd(pod):
    s = ((pod or {}).get("ssh") or {}).get("direct") or {}
    if not s.get("host"): return None
    return s["host"], int(s["port"]), s.get("username") or "root"


def check(a):
    pods = list_pods()
    print(f"auth OK; {len(pods)} pod(s) on the account:")
    for p in pods:
        print(f"  {p['name']}  {p['status']}  ${p.get('cost')}/h  {(p.get('gpu') or {}).get('id')}  created {p.get('createdAt')}")
    L = ledger(); rem = a.max_usd - L["spent_usd"]
    c = candidates()
    print(f"ledger: spent ${L['spent_usd']:.2f}, remaining ${rem:.2f} of ${a.max_usd:.2f}")
    for gid, cloud, price, av in c:
        print(f"  candidate {gid} {cloud} ${price:.2f}/h availability {av}; {a.max_hours} h worst case ${price * (a.max_hours + MARGIN_H):.2f}")
    if not c: print("  no preferred 80 GB-class GPU currently available")


def main():
    global LEDGER, GPU_PREF, CLOUDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-file"); ap.add_argument("--check", action="store_true")
    ap.add_argument("--bundle"); ap.add_argument("--job")
    ap.add_argument("--max-usd", type=float, default=9.0)
    ap.add_argument("--max-hours", type=float, default=4.0)
    ap.add_argument("--results", default=str(HERE.parent.parent / "results" / "runpod"))
    ap.add_argument("--ledger", default=str(LEDGER), help="separate ledger per paper/budget")
    ap.add_argument("--name", default="nr-jensun")
    ap.add_argument("--disk", type=int, default=80)
    ap.add_argument("--gpus", default="", help="comma-separated GPU ids overriding GPU_PREF")
    ap.add_argument("--community-only", action="store_true")
    ap.add_argument("--sync-min", type=float, default=10.0, help="rsync /workspace/out back every N minutes")
    ap.add_argument("--max-poll-failures", type=int, default=20, help="terminate only after this many consecutive failed polls (~1 min each)")
    ap.add_argument("--attach", help="re-attach the watchdog to the RUNNING pod with this name (its job already started); "
                                     "spend continues the open ledger entry")
    a = ap.parse_args()
    LEDGER = Path(a.ledger)
    if a.community_only: CLOUDS = ("COMMUNITY",)
    if a.gpus: GPU_PREF = [g.strip() for g in a.gpus.split(",")]
    load_key(a.env_file)
    if a.check:
        check(a); return
    attach = None
    if a.attach:
        cand = [p for p in list_pods() if p.get("name") == a.attach and p.get("status") == "RUNNING"]
        if len(cand) != 1: sys.exit(f"--attach: expected one RUNNING pod named {a.attach}, found {len(cand)}")
        attach = get_pod(cand[0]["id"])  # the list view omits ssh details
    elif not (a.bundle and a.job):
        sys.exit("--bundle and --job are required to launch")
    L = ledger(); remaining = a.max_usd - L["spent_usd"]
    if not SSH_KEY.exists():
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(SSH_KEY), "-C", "nr-runpod"], check=True)
    pub = SSH_KEY.with_suffix(".pub").read_text().strip()
    pod = attach
    for gid, cloud, price, _ in ([] if attach else candidates()):
        if price * (a.max_hours + MARGIN_H) > remaining:
            print(f"skip {gid} {cloud}: worst case ${price * (a.max_hours + MARGIN_H):.2f} > remaining ${remaining:.2f}"); continue
        body = {"name": a.name, "image": IMAGE, "cloud": cloud, "gpu": {"id": gid, "count": 1, "minCudaVersion": "12.8"},
                "disk": a.disk, "ports": ["22/tcp"], "startSsh": True, "env": {"PUBLIC_KEY": pub}}
        try:
            st, d = api("POST", "/pods", body)
        except ApiError as e:
            print(f"create {gid} {cloud} failed: {e}"); continue
        if st == 202:  # queued (should not happen without `queue`): cancel and try the next type
            api("DELETE", f"/queued-pods/{d['id']}", ok=(200, 204, 404)); print(f"{gid} queued -> cancelled"); continue
        pod = d; break
    if not pod:
        sys.exit("no pod created (no affordable available GPU)")
    pid, rate, t0 = pod["id"], float(pod.get("cost") or 0), time.time()
    if rate <= 0:
        terminate(pid); sys.exit("pod reported no hourly cost; terminated to be safe")
    if attach:
        open_e = [e for e in L["pods"] if e.get("pod") == pid[:4] + "..." and "end" not in e]
        if not open_e: sys.exit("--attach: no open ledger entry for this pod")
        entry = open_e[-1]
        import datetime
        t0 = datetime.datetime.strptime(entry["start"], "%Y-%m-%dT%H:%M:%S%z").timestamp()
        print(f"attached to {a.attach}: started {entry['start']}, ~${rate * (time.time() - t0) / 3600:.2f} so far", flush=True)
    else:
        entry = {"pod": pid[:4] + "...", "gpu": pod["gpu"]["id"], "cloud": pod.get("cloud"), "rate_usd_h": rate, "start": time.strftime("%FT%T%z")}
        L["pods"].append(entry); save_ledger(L)
    state = {"done": False}

    def spent():
        return rate * ((time.time() - t0) / 3600 + MARGIN_H)

    def finish(reason):
        if state["done"]: return
        state["done"] = True
        print(f"finishing: {reason}", flush=True)
        try:
            tgt = ssh_cmd(get_pod(pid))
            if tgt and reason != "budget stop":  # budget stop leaves no room; periodic syncs already copied partial results
                Path(a.results).mkdir(parents=True, exist_ok=True)
                subprocess.run(["rsync", "-a", "-e", f"ssh -i {SSH_KEY} -p {tgt[1]} -o StrictHostKeyChecking=no -o ConnectTimeout=20",
                                f"{tgt[2]}@{tgt[0]}:/workspace/out/", a.results + "/"], timeout=min(1800, max(60, (remaining - spent()) / rate * 3600 - 120)))
        except Exception as e:
            print(f"result copy failed: {e}", flush=True)
        ok = terminate(pid)
        entry.update(end=time.strftime("%FT%T%z"), est_usd=round(spent(), 4), reason=reason, terminated_verified=ok)
        b = billed(pid); entry["billed_usd"] = b
        L["spent_usd"] = round(L["spent_usd"] + max(entry["est_usd"], b or 0), 4); save_ledger(L)
        print(f"pod cost ~${entry['est_usd']:.2f} (billed so far: {b}); ledger total ${L['spent_usd']:.2f}", flush=True)

    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, lambda *_: (finish("signal"), sys.exit(1)))
    try:
        tgt = ssh_cmd(attach) if attach else None
        while not tgt:
            if spent() >= remaining or time.time() - t0 > 900:
                finish("pod did not come up in 15 min"); return
            time.sleep(15)
            p = get_pod(pid)
            if p is None or p.get("status") in ("ERROR", "TERMINATED", "EXITED"):
                finish(f"pod status {p and p.get('status')}"); return
            if p.get("status") == "RUNNING":
                tgt = ssh_cmd(p)
                # v2 has no public-IP request field; a community host without one never exposes direct SSH
                if not tgt and (p.get("runtime") or {}).get("uptime", 0) > 180:
                    finish("no public IP (no direct SSH) - retry on another host"); sys.exit(5)
        host, port, user = tgt
        ssh = ["ssh", "-i", str(SSH_KEY), "-p", str(port), "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=20", f"{user}@{host}"]
        for _ in range(20):
            if subprocess.run(ssh + ["true"]).returncode == 0: break
            time.sleep(15)
        if not attach:
            subprocess.run(["scp", "-i", str(SSH_KEY), "-P", str(port), "-o", "StrictHostKeyChecking=no", a.bundle, f"{user}@{host}:/workspace/job.tgz"], check=True)
            subprocess.run(ssh + [f"mkdir -p /workspace/out && cd /workspace && tar xzf job.tgz && (nohup bash -c '{a.job}; echo $? > /workspace/out/EXIT' > /workspace/out/job.log 2>&1 &)"], check=True)
        last_sync = time.time()

        def sync(timeout=600):
            Path(a.results).mkdir(parents=True, exist_ok=True)
            subprocess.run(["rsync", "-a", "-e", f"ssh -i {SSH_KEY} -p {port} -o StrictHostKeyChecking=no -o ConnectTimeout=20",
                            f"{user}@{host}:/workspace/out/", a.results + "/"], timeout=timeout)
        fails = 0  # consecutive failed polls; a transient ssh/API hiccup must not end the run
        while True:
            time.sleep(60)
            if spent() >= remaining - rate * 0.1:
                finish("budget stop"); return
            if time.time() - t0 > a.max_hours * 3600:
                finish("max hours"); return
            if time.time() - last_sync > a.sync_min * 60:
                try: sync()
                except Exception as e: print(f"periodic sync failed: {type(e).__name__}", flush=True)
                last_sync = time.time()
            try:
                p = get_pod(pid)
                if p is None or p.get("status") in ("ERROR", "TERMINATED", "EXITED"):
                    finish(f"pod status {p and p.get('status')}"); return
                r = subprocess.run(ssh + ["cat /workspace/out/EXIT 2>/dev/null; tail -1 /workspace/out/job.log 2>/dev/null"], capture_output=True, text=True, timeout=90)
                if r.returncode == 255: raise RuntimeError("ssh failed")
                fails = 0
            except Exception as e:
                fails += 1
                print(f"[{time.strftime('%H:%M')}] ~${spent():.2f} | poll failed ({type(e).__name__}), {fails} in a row", flush=True)
                if fails >= a.max_poll_failures:
                    finish(f"unreachable for {fails} polls"); return
                continue
            out = r.stdout.strip()
            print(f"[{time.strftime('%H:%M')}] ~${spent():.2f} | {out[-150:]}", flush=True)
            if out.split("\n")[0].isdigit():
                finish("job exited rc=" + out.split("\n")[0]); return
    except BaseException as e:
        finish(f"exception {type(e).__name__}")
        raise


if __name__ == "__main__":
    main()
