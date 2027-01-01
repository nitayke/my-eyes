"""The training of one /improve round, from the job to the verdict, without an agent: it prints a few lines and ends once, so a session sleeps meanwhile (run it in the background).

    P=ml/.venv/Scripts/python
    $P ml/improve/train.py check SPEC.json                       # free: builds the job, looks for every file, asks for today's price. Nothing is rented or pushed
    $P ml/improve/train.py go SPEC.json --ok-dollars 4           # rents ONE machine, trains, brings the weights, destroys the machine, judges. Only with the user's yes to exactly this sum
    $P ml/improve/train.py go SPEC.json                          # "where": "kaggle": free
    $P ml/improve/train.py judge SPEC.json                       # only the last part: judge_student.sh, then round.py verdict (~20-30 minutes on this PC)
    $P ml/improve/train.py resume SPEC.json                      # after this PC was closed: goes back to the machine that still works, or says that it is gone. Rents nothing
    $P ml/improve/train.py destroy                               # whatever machine an earlier run left behind (its id is in ml/out/improve/machine.json)

SPEC (ml/improve/specs/NAME.json; what is not said comes from BASE, the recipe of f34b):
  {"name": "f35", "change": "the one thing that is different", "where": "vast", "hours": 6, "run": {"steps": 45000}, "files": {"new/teacher-ft19/ft_last.pt": "ml/out/ft19_vast/ft_last.pt"}, "before": ["ml/out/vast/draw.py"], "runs": 2}
  runs: 2 = the same training twice with other seeds, one after the other on one GPU, and the mean of their weights is judged (LESSONS.md: the mean beats one run). Cheaper than two GPUs, and the machine needs this PC less.
  files: from this PC to /kaggle/input of the machine. before: scripts that make packs there (they write into HP_OUT; ml/vast/make_jobs.py draw writes one). kernels / datasets: more Kaggle sources.
Money: the time cap is the smaller of `hours` and what the allowed sum buys. The machine is destroyed at the end, after an error and after Ctrl+C; and it asks for its own end when the cap is over, in case this PC is off.
"""
import base64
import glob
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
os.chdir(ROOT)
OUT, PY, VAST, KAGGLE = "ml/out/improve", sys.executable, os.path.abspath("ml/out/vast_venv/Scripts/vastai.exe"), os.path.abspath("ml/.venv/Scripts/kaggle.exe")
BASH = next(f for f in (r"C:\Program Files\Git\bin\bash.exe", shutil.which("bash")) if f and os.path.exists(f))  # not the bash of WSL
ASSET = "apps/android-spike/app/src/main/assets/modesty_320.json"
IMAGE = "pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime"
OFFER = "gpu_name=RTX_4090 num_gpus=1 reliability>0.98 inet_down>800 cpu_cores_effective>=24 cpu_ram>64 disk_space>160 geolocation in [US,CA] rentable=true"
DISK, SENDERS = 150, 4
BASE = dict(packs="base,oi6,oi7,oi8,oi9p0,oi9p1,app0,app1,app2,app3,soc0,emoji,draw0", exam_rows="socheld,drawheld", shares="/social/=0.27,/draw/=0.06,/phone_synth_emoji/=0.01", teachers="ft19*6+lp1v9_raw=40:40,ft20=30:30,lp2v9=30:30",
            patch_from="0", init="f34m_raw.pt", drop="drop.json,minors.json,drop32.json,drop34.json", more="more34.json", nude_mix=.15, steps=30000, bs=512, fresh_bs=256, buffer=16000, warm=300, saves=10, log_every=250, compile=2, resume=1,
            two=0, trust=0, same_view=1, same_jitter=1, dropout=0.0, phone_share=.07, app_share=.08, phone_min=150, strata="0.25,0.2,0.15", out_weight="1,1.2,1.2,0.3,1.5,2", soft_pos="1,1,1,1,2,2", zone_weight=.3, patch=5.0, feat_end=.3,
            held_public=6000, held_from="oi_fetch3,oi_fetch4,oi_fetch5", workers=22)
FILES = {"new/teacher-ft19/ft_last.pt": "ml/out/ft19_vast/ft_last.pt", "new/teacher-ft20/ft_last.pt": "ml/out/ft20_vast/ft_last.pt", "new/drop34.json": "ml/out/vast/drop34.json", "new/more34.json": "ml/out/vast/more34.json",
         "new/f31v9h.pt": "ml/out/f31/f31v9h.pt", "new/f34m_raw.pt": "ml/out/f34/f34m_raw.pt", "probe_heads.new": "ml/out/ft14_inputs/probe_heads.pt"}
CODE = ("kaggle_long/probe.py", "merge_teachers.py", "train_long.py", "train_tpu.py", "train_student.py", "phone_look.py", "dataset.py", "levels.py", "exp0_eval.py")


def say(*a):
    print(time.strftime("%H:%M"), *a, flush=True)


def spec(f):
    s = json.load(open(f, encoding="utf-8"))
    if not s.get("change") or not s.get("name", "").isalnum():
        sys.exit("a spec needs a name (letters and digits) and `change`: the one thing that is different from the last run")
    unknown = {k for k in s.get("run", {}) if "--" + k.replace("_", "-") not in open("ml/train_long.py", encoding="utf-8").read()} - {"packs", "teachers", "shape"}
    if unknown:
        sys.exit(f"ml/train_long.py has no option {unknown}")
    if s.get("alone"):  # the spec names every source itself (clean packs, merged teachers): nothing of BASE's old packs, no files from this PC but its own
        s = {"before": [], **s}
        return {**dict(where="vast", hours=6, runs=1, kernels=[], datasets=[], files={}), **s, "run": {**BASE, **s.get("run", {})}}
    s = {**dict(where="vast", hours=6, before=["ml/out/vast/draw.py"], runs=1, kernels=[], datasets=[]), **s}
    return {**s, "run": {**BASE, **s.get("run", {})}, "files": {**FILES, **s.get("files", {})}}


def names(s):
    return [s["name"]] if s["runs"] == 1 else [s["name"] + "abcd"[k] for k in range(s["runs"])]


def on_machine(s):
    return [one_job(s, n, k) for k, n in enumerate(names(s))][0]


def one_job(s, n, seed, copy=False):
    """The training as one file, as ml/vast/make_jobs.py f34 writes it."""
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for f in CODE:
            z.write(f"ml/{f}", os.path.basename(f))
    t = open("ml/kaggle_long/template.py", encoding="utf-8").read()
    for a, v in (("__RUN__", repr(dict(s["run"], name=n, seed=seed))), ("__CODE__", repr(base64.b85encode(b.getvalue()).decode())), ("if room > size + 8e9:", "if room > size + 8e9:" if copy else "if False:")):  # on VAST the packs are on this disk already, on Modal (copy) they are on a network volume
        if t.count(a) != 1:
            sys.exit(f"ml/kaggle_long/template.py changed: {a}")
        t = t.replace(a, v)
    t = t.replace('"/tmp', f'"/tmp/{n}').replace('"/kaggle/working', '"/root/out')
    compile(t, "job", "exec")
    os.makedirs(f"{OUT}/{s['name']}", exist_ok=True)
    f = f"{OUT}/{s['name']}/{n}.py"
    open(f, "w", encoding="utf-8", newline="\n").write(t)
    return f


def vast(*a, raw=True):
    p = subprocess.run([VAST, *map(str, a), *(["--raw"] if raw else [])], stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", timeout=90)
    if not raw:
        return p.stdout
    try:
        return json.loads(p.stdout)
    except ValueError:
        raise RuntimeError(f"vastai {a[0]} {a[1]}: {(p.stdout + p.stderr)[-200:]}") from None


def price(o, hours):
    return hours * (o["dph_total"] + DISK * max(0.0, o["storage_cost"]) / 720) + 65 * o["inet_down_cost"] + 1 * o["inet_up_cost"]


def offers(hours):
    return sorted((o for o in vast("search", "offers", OFFER, "-o", "dph") if o["disk_space"] > DISK), key=lambda o: price(o, hours))


def check(s):
    missing = [f for f in [*s["files"].values(), *s["before"]] if not os.path.exists(f)]
    if missing and s["where"] == "vast":
        sys.exit(f"missing on this PC: {missing}")
    if s["where"] == "kaggle":
        return say("kaggle: the quota"), print(subprocess.run([KAGGLE, "quota"], stdout=subprocess.PIPE, text=True).stdout)
    f, best, credit = on_machine(s), offers(s["hours"])[:3], vast("show", "user")["credit"]
    say(f"{s['name']}: {s['change']}; {f} is {os.path.getsize(f) // 1000} KB, {s['run']['steps']} steps; credit ${credit:.2f}")
    for o in best:
        print(f"   offer {o['id']}: ${o['dph_total']:.2f}/h, {o['geolocation']}, {o['cpu_cores_effective']:.0f} cores, {o['inet_down']:.0f} Mb/s: at most ${price(o, s['hours']):.2f} for {s['hours']} h")
    return best, credit


class Machine:
    def __init__(self, o, hours, name):
        self.t0, self.end, self.id, self.dph, self.where = time.time(), time.time() + hours * 3600, None, o["dph_total"], None
        self.key, self.send = f"{OUT}/{name}/key_pc", f"{OUT}/{name}/key_send"
        for k in (self.key, self.send):
            if not os.path.exists(k):
                subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "improve", "-f", k], check=True)
        guard = base64.b64encode(open("ml/improve/guard.sh", "rb").read().replace(b"\r", b"")).decode()
        boot = f"touch ~/.no_auto_tmux; mkdir -p /kaggle/input/new /root/app /root/out; echo {guard} | base64 -d > /root/guard.sh; nohup bash /root/guard.sh {int(hours * 3600)} 3600 > /dev/null 2>&1 &"
        got = vast("create", "instance", o["id"], "--image", IMAGE, "--disk", DISK, "--ssh", "--direct", "--label", f"improve-{name}", "--cancel-unavail", "--onstart-cmd", boot)
        self.id = got.get("new_contract")
        if not self.id:
            raise RuntimeError(f"not rented: {got.get('msg', got.get('error'))}")
        self.note(name, False)
        say(f"rented {self.id} at ${self.dph:.2f}/h until {time.strftime('%H:%M', time.localtime(self.end))} at the latest")

    @classmethod
    def again(cls, q):
        m = cls.__new__(cls)
        m.__dict__.update({k: q[k] for k in ("t0", "end", "id", "dph", "where", "key", "send")})
        return m

    def note(self, name, started):
        json.dump(dict({k: getattr(self, k) for k in ("t0", "end", "id", "dph", "where", "key", "send")}, name=name, started=started), open(f"{OUT}/machine.json", "w"))

    def left(self):
        if time.time() > self.end:
            raise RuntimeError("the time cap is over")
        return self.end - time.time()

    def opt(self):
        return ["-i", self.key, "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=20", "-o", "BatchMode=yes"]

    def start(self, script, log, end="/dev/null"):
        """In the background, with nothing that holds the ssh connection open."""
        self.sh(f"cd /root/app; nohup bash -c 'bash {script} > {log} 2>&1; echo $? > {end}' > /dev/null 2>&1 < /dev/null &", 60)

    def sh(self, c, timeout=120, ok=True):
        p = subprocess.run(["ssh", *self.opt(), "-p", str(self.where[1]), f"root@{self.where[0]}", c], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        if ok and p.returncode:
            raise RuntimeError(f"on the machine: {c[:80]}: {p.stdout[-300:]}")
        return p.stdout

    def soft(self, c):
        """For looking: a broken connection is no reason to give up, and ssh's own words ("Connection reset ...") are never an answer (28 Dec 2026: they were read as END, and a healthy machine was destroyed)."""
        try:
            p = subprocess.run(["ssh", *self.opt(), "-p", str(self.where[1]), f"root@{self.where[0]}", c], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", timeout=60)
        except (subprocess.TimeoutExpired, OSError):
            return ""
        return "" if p.returncode == 255 else p.stdout

    def put(self, a, b):
        self.sh(f"mkdir -p {os.path.dirname(b)}")
        for _ in range(3):
            if not subprocess.run(["scp", "-q", *self.opt(), "-P", str(self.where[1]), a, f"root@{self.where[0]}:{b}"], timeout=1800).returncode:
                return
        raise RuntimeError(f"could not send {a}")

    def put_big(self, a, b, part=4_000_000):
        """In eight connections: one alone fell to 0.15 MB a second (28 Dec 2026), eight carried 125 MB in 70 s."""
        data, t = open(a, "rb").read(), f"/root/up_{hashlib.md5(b.encode()).hexdigest()[:8]}"
        self.sh(f"mkdir -p {t} {os.path.dirname(b)}")

        def up(q):
            v = data[q:q + part]
            for _ in range(15):
                try:
                    r = subprocess.run(["ssh", *self.opt(), "-p", str(self.where[1]), f"root@{self.where[0]}", f"cat > {t}/{q:012d}; md5sum {t}/{q:012d}"], input=v, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=240)
                    if r.stdout[:32].decode() == hashlib.md5(v).hexdigest():
                        return
                except subprocess.TimeoutExpired:
                    pass
                time.sleep(3)
            raise RuntimeError(f"could not send {a}")
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(up, range(0, len(data), part)))
        self.sh(f"cat {t}/0* > {t}/all && mv {t}/all {b} && rm -r {t}")

    def get(self, a, b):
        try:
            good = not subprocess.run(["scp", "-q", *self.opt(), "-P", str(self.where[1]), f"root@{self.where[0]}:{a}", b + ".part"], stderr=subprocess.DEVNULL, timeout=600).returncode
        except subprocess.TimeoutExpired:
            good = False
        if good:
            os.replace(b + ".part", b)
        return good

    def wait(self, what, look, every=20, most=1800):
        t = time.time()

        def safe():
            try:
                return look()
            except (RuntimeError, subprocess.TimeoutExpired, OSError):  # the line, or this PC slept
                return False
        while not safe():
            self.left()
            if time.time() - t > most:
                raise RuntimeError(f"gave up after {most // 60} minutes: {what}")
            time.sleep(every)
        say(f"{what} ({(time.time() - t) / 60:.0f} min)")

    def up(self):
        def look():
            i = vast("show", "instance", self.id)
            p = ((i.get("ports") or {}).get("22/tcp") or [{}])[0].get("HostPort")
            if i.get("actual_status") != "running" or not p:
                return False
            self.where = (i["public_ipaddr"].strip(), int(p))
            return "fine" in self.soft("echo fine")
        for k in (self.key, self.send):
            vast("attach", "ssh", self.id, open(k + ".pub").read().strip(), raw=False)
        self.wait("the machine answers", look, most=900)


def destroy(i=None):
    f = f"{OUT}/machine.json"
    i = i or (json.load(open(f))["id"] if os.path.exists(f) else None)
    if not i:
        return say("no machine on record")
    for _ in range(6):
        try:
            subprocess.run([VAST, "destroy", "instance", str(i), "-y"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, timeout=90)
            if not any(v["id"] == i for v in vast("show", "instances")):
                os.path.exists(f) and os.remove(f)
                return say(f"machine {i} is destroyed (checked in the list)")
        except (RuntimeError, subprocess.TimeoutExpired):
            pass
        time.sleep(20)
    say(f"!!! MACHINE {i} COULD NOT BE DESTROYED: do it at https://cloud.vast.ai/instances/ now, it costs money")


def steps(log):
    out = []
    for v in log.splitlines():
        if '{"step"' in v:
            try:
                out.append(json.loads(v[v.index("{"):]))
            except ValueError:
                pass
    return out


def sick(q):
    """Does it learn? Looked at from step 1,500 on (LESSONS.md, "A finite loss is not learning")."""
    if len(q) > 1 and q[-1]["skipped"] > .02 * q[-1]["step"]:
        return f"{q[-1]['skipped']} of {q[-1]['step']} steps were skipped"
    if q and q[-1]["loss"] != q[-1]["loss"]:
        return "the loss is not a number"
    if q and q[-1]["step"] >= 5000 and min(v["gap_new"] for v in q[-4:]) > 1.1 * q[0]["gap_new"]:
        return f"the distance on new views does not fall: {q[0]['gap_new']} -> {q[-1]['gap_new']}"


def senders(s, m):
    """Free Kaggle CPU jobs bring the packs (ml/vast/send_template.py): this PC's line is slow, and no Kaggle token goes to the machine."""
    base = json.load(open("ml/kaggle_long/long-f33mix0/kernel-metadata.json"))
    base.pop("machine_shape", None)
    if s.get("alone"):
        base.update(dataset_sources=[], kernel_sources=[])
    skip, dirs = [".log", "/state.pt", "ft_scores", "look.tar", "__results__", "soc_scores", "/ema_"], []  # the old teachers go too: ml/out/vast/draw.py needs them (28 Dec 2026: left out, the job died after 45 minutes)
    for k in range(SENDERS):
        d = f"{OUT}/{s['name']}/send{k}"
        os.makedirs(d, exist_ok=True)
        t = open("ml/vast/send_template.py", encoding="utf-8").read().replace("__WHERE__", repr((*m.where, open(m.send).read(), skip, [], k, SENDERS)))
        open(f"{d}/run.py", "w", encoding="utf-8", newline="\n").write(t)
        slug = f"modesty-improve-send{k}"
        json.dump(dict(base, id=f"nitayke/{slug}", title=slug, enable_gpu=False, dataset_sources=base["dataset_sources"] + [f"nitayke/modesty-{v}" for v in s["datasets"]],
                       kernel_sources=base["kernel_sources"] + [f"nitayke/modesty-{v}" for v in s["kernels"]]), open(f"{d}/kernel-metadata.json", "w", newline="\n"), indent=1)
        dirs.append(d)
    if subprocess.run([PY, "ml/kaggle_push.py", "5400", *dirs], stdout=subprocess.PIPE).returncode:
        raise RuntimeError("the sending jobs were not pushed")


def keeper(s, m):
    d, slug = f"{OUT}/{s['name']}/keeper", "modesty-improve-keeper"
    os.makedirs(d, exist_ok=True)
    left = int(min(m.left(), 11.8 * 3600))
    t = open("ml/improve/keeper.py", encoding="utf-8").read().replace("__WHERE__", repr((*m.where, open(m.send).read()))).replace("__SECONDS__", str(left - 900))
    open(f"{d}/run.py", "w", encoding="utf-8", newline="\n").write(t)
    json.dump(dict(id=f"nitayke/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True, dataset_sources=[], competition_sources=[], kernel_sources=[]),
              open(f"{d}/kernel-metadata.json", "w", newline="\n"), indent=1)
    if subprocess.run([PY, "ml/kaggle_push.py", str(left), d], stdout=subprocess.PIPE).returncode:
        raise RuntimeError("the keeper was not pushed")


def from_kaggle(s, d):
    """What the keeper saved, when the machine is gone."""
    t = f"{d}/kept"
    subprocess.run([KAGGLE, "kernels", "output", "nitayke/modesty-improve-keeper", "-p", t, "-o"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ, PYTHONUTF8="1"))
    for n in names(s):
        log, w = f"{t}/out/{n}.log", f"{t}/out/{n}/last_ema.pt"
        if os.path.exists(log) and "min] exit 0" in open(log, encoding="utf-8", errors="replace").read() and os.path.exists(w):
            shutil.copyfile(w, f"{d}/{n}_last.pt")
            shutil.copyfile(log, f"{d}/{n}.log")
            say(f"{n}: its last weights were kept on Kaggle")


def rent(s, dollars):
    if os.path.exists(f"{OUT}/machine.json"):
        sys.exit("a machine of an earlier run is still on record: `resume` goes back to it, `destroy` ends it")
    best, credit = check(s)
    best = [o for o in best if price(o, s["hours"]) <= dollars] or sys.exit(f"nothing fits into ${dollars}: say fewer hours, or ask the user for more")
    if credit < price(best[0], s["hours"]):
        sys.exit(f"the credit (${credit:.2f}) does not cover ${price(best[0], s['hours']):.2f}: the user has to add some")
    d, n, m = f"{OUT}/{s['name']}", s["name"], None
    try:
        m = Machine(best[0], s["hours"], n)
        m.up()
        m.note(n, False)
        m.put("ml/vast/setup.sh", "/root/app/setup.sh")
        m.start("setup.sh", "/root/setup.log")
        m.wait("the machine can end itself", lambda: m.soft("cat /root/self.txt").strip() == "200", most=300)
        big = {b: f"/kaggle/input/{a}" for a, b in s["files"].items() if os.path.getsize(b) > 3e7}
        for a, b in s["files"].items():
            if b not in big:
                m.put(b, f"/kaggle/input/{a}")
        for v in names(s):
            m.put(f"{d}/{v}.py", f"/root/app/{v}.py")
        for i, f in enumerate(s["before"]):
            m.put(f, f"/root/app/before{i}.py")
        # From here on the machine and Kaggle do not need this PC: the job itself waits for the packs and the big files, the keeper brings the weights to Kaggle
        there = [f'for i in $(seq 360); do [ "$(md5sum {b} 2>/dev/null | cut -c1-32)" = {v} ] && break; sleep 5; done; [ "$(md5sum {b} | cut -c1-32)" = {v} ]' for b, v in ((b, hashlib.md5(open(a, "rb").read()).hexdigest()) for a, b in big.items())]
        do = ["set -e", "touch /root/out/STARTED", *there, "until grep -qx ready /root/setup.log; do sleep 5; done", f"for i in $(seq 360); do [ $(ls /kaggle/SENT_* 2>/dev/null | wc -l) = {SENDERS} ] && break; sleep 10; done; [ $(ls /kaggle/SENT_* | wc -l) = {SENDERS} ]", "export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false GUIDE=v9", 'for f in $(find /kaggle/input -name probe_heads.pt); do cp /kaggle/input/probe_heads.new "$f"; done']
        for i in range(len(s["before"])):
            do.append(f"mkdir -p /root/pack{i} /root/tmp{i}; WORKERS=20 HP_ROOT=/kaggle/input HP_OUT=/root/pack{i} HP_TMP=/root/tmp{i} python before{i}.py > /root/out/before{i}.log 2>&1; mv /root/pack{i}/*.bin /root/pack{i}/rows_*.json /kaggle/input/new/; rm -rf /root/tmp{i}")
        do += [f"python {v}.py > /root/out/{v}.log 2>&1" for v in names(s)]
        open(f"{d}/all.sh", "w", encoding="utf-8", newline="\n").write("\n".join(do) + "\n")
        m.put(f"{d}/all.sh", "/root/app/all.sh")
        m.wait("rsync is there", lambda: "/" in m.soft("which rsync"), every=5, most=600)
        with ThreadPoolExecutor(2) as ex:
            for r in (ex.submit(senders, s, m), ex.submit(keeper, s, m)):
                r.result()
        m.start("all.sh", "/root/out/all.log", "/root/out/END")
        for a, b in big.items():
            m.put_big(a, b)
            say(a, "is there")
    except BaseException:
        over(m)
        raise
    m.note(n, True)
    say("started: from now on this PC may be closed")
    follow(m, s, d)


def follow(m, s, d):
    """Gives the machine back only when the weights are here, the training is bad or the time is over (RuntimeError). Any other trouble is this PC's own: the machine works on, `resume` goes back to it."""
    try:
        watch(m, s, d)
    except RuntimeError:
        over(m)
        from_kaggle(s, d)
        if not all(os.path.exists(f"{d}/{n}_last.pt") for n in names(s)):
            raise
    else:
        over(m)
    mean(s, d)


def watch(m, s, d):
    kept, told, have = {}, {}, set()
    while True:
        end = m.soft("cat /root/out/END 2>/dev/null").strip()
        end = end if end.isdigit() else ""  # only an exit code is an end
        for n in names(s):
            if n in have or not m.get(f"/root/out/{n}.log", f"{d}/{n}.log"):
                continue
            log = open(f"{d}/{n}.log", encoding="utf-8", errors="replace").read()
            q = steps(log)
            if q and q[-1]["step"] >= told.get(n, 0) + 5000:
                told[n] = q[-1]["step"]
                say(f"{n} step {told[n]}: gap_new {q[-1]['gap_new']} (first {q[0]['gap_new']}), skipped {q[-1]['skipped']}, {q[-1]['ms']:.0f} ms a step")
            if q and q[-1]["step"] >= 1500 and sick(q):
                raise RuntimeError(f"stopped, it does not learn: {sick(q)}")
            new = m.soft(f"cd /root/out/{n} 2>/dev/null && ls -t ema_*.pt | grep -v fp16 | head -1").strip()
            if new.endswith(".pt") and new != kept.get(n) and m.get(f"/root/out/{n}/{new}", f"{d}/{n}_latest_ema.pt"):
                kept[n] = new
            if "min] exit 0" in log and m.get(f"/root/out/{n}/last_ema.pt", f"{d}/{n}_last.pt"):  # brought here at once, not only at the very end
                m.get(f"/root/out/{n}/log.json", f"{d}/{n}_log.json")
                have.add(n)
                say(f"{n} is over, its weights are here")
        if len(have) == len(names(s)):
            return
        if end and end != "0":
            raise RuntimeError(f"the job failed, exit {end}: " + m.soft("tail -qc 500 /root/out/*.log"))
        m.left()
        if not m.soft("echo fine").strip():
            try:
                gone = not any(v["id"] == m.id for v in vast("show", "instances"))
                if gone:  # one empty answer proves nothing
                    time.sleep(60)
                    gone = not any(v["id"] == m.id for v in vast("show", "instances"))
            except (RuntimeError, subprocess.TimeoutExpired, OSError):  # this PC has no line
                gone = False
            if gone:
                raise RuntimeError("the machine is gone")
        time.sleep(120)


def mean(s, d):
    import torch
    v = [torch.load(f"{d}/{n}_last.pt", map_location="cpu") for n in names(s)]
    torch.save({k: sum(q[k].float() for q in v).div(len(v)).to(v[0][k].dtype) if v[0][k].is_floating_point() else v[0][k] for k in v[0]}, f"{d}/raw.pt")
    say(f"raw.pt = the mean of {names(s)}")


def resume(s):
    """This PC may be closed at any moment. The machine works on alone until its time is over, and keeps the weights only until then."""
    f, d = f"{OUT}/machine.json", f"{OUT}/{s['name']}"
    if os.path.exists(f):
        q = json.load(open(f))
        if q["name"] != s["name"]:
            sys.exit(f"the machine on record works on {q['name']}")
        if not any(v["id"] == q["id"] for v in vast("show", "instances")):
            os.remove(f)
            say("the machine has ended itself")
            return resume(s)
        m = Machine.again(q)
        if not q["started"]:
            if m.where and "x" in m.soft("[ -e /root/out/STARTED ] && echo x"):  # closed in the second between the start and the note
                m.note(s["name"], True)
                return resume(s)
            over(m)
            sys.exit("this PC was closed before the training began: the machine is given back, start again with `go`")
        say(f"back at machine {m.id}")
        return follow(m, s, d)
    if not os.path.exists(f"{d}/raw.pt") and not all(os.path.exists(f"{d}/{n}_last.pt") for n in names(s)):
        from_kaggle(s, d)
    if not os.path.exists(f"{d}/raw.pt") and all(os.path.exists(f"{d}/{n}_last.pt") for n in names(s)):
        mean(s, d)
    elif not os.path.exists(f"{d}/raw.pt"):
        sys.exit(f"no machine on record, and not all the weights are here or on Kaggle; look into {d}")


def over(m):
    if m and m.id:
        destroy(m.id)
        say(f"about ${(time.time() - m.t0) / 3600 * m.dph:.2f} for the GPU, traffic and disk come on top")
    elif m is None and os.path.exists(f"{OUT}/machine.json"):
        destroy()


def on_kaggle(s):
    n, d = s["name"], f"{OUT}/{s['name']}"
    os.makedirs(d, exist_ok=True)
    slug = f"improve-{n}"
    subprocess.run([PY, "ml/kaggle_long/make.py", json.dumps(dict(s["run"], name=n, gpu=1, two=1, workers=4, kernels=s["kernels"], datasets=s["datasets"])), slug], check=True, stdout=subprocess.DEVNULL)
    if subprocess.run([PY, "ml/kaggle_push.py", str(int(s["hours"] * 3600)), f"ml/kaggle_long/{slug}"]).returncode:
        sys.exit("not pushed")
    k, env, t0 = KAGGLE, dict(os.environ, PYTHONUTF8="1"), time.time()
    while True:
        time.sleep(300)
        v = subprocess.run([k, "kernels", "status", f"nitayke/modesty-{slug}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env).stdout
        if "COMPLETE" in v:
            break
        if "ERROR" in v or "CANCEL" in v or time.time() - t0 > 24 * 3600:
            sys.exit(f"the job ended badly: {v[-200:]}")
    subprocess.run([k, "kernels", "output", f"nitayke/modesty-{slug}", "-p", f"{d}/kaggle"], stdout=subprocess.DEVNULL, env=env)
    shutil.copyfile(glob.glob(f"{d}/kaggle/**/last_ema.pt", recursive=True)[0], f"{d}/raw.pt")


def judge(s):
    n, d, now = s["name"], f"{OUT}/{s['name']}", json.load(open(ASSET, encoding="utf-8"))
    if not os.path.exists(f"{d}/raw.pt"):
        sys.exit(f"no weights: {d}/raw.pt")
    env = dict(os.environ, PYTHONUTF8="1", HF_HUB_OFFLINE="1")
    log = open(f"{d}/judge_run.log", "w", encoding="utf-8")
    subprocess.run([PY, "ml/real_use.py", "--new-reports"], check=True, stdout=log, stderr=log, env=env)
    say("judging, 20-30 minutes")
    subprocess.run([BASH, "ml/judge_student.sh", n, f"{d}/raw.pt", d, f"{now['model']}={now['ckpt']}@{ASSET}"], check=True, stdout=log, stderr=log, env=env)
    side = json.load(open(f"{d}/{n}.json", encoding="utf-8"))
    side.update(ckpt=f"{d}/{n}.pt", note=s["change"])
    json.dump(side, open(f"{d}/{n}.json", "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False)
    subprocess.run([PY, "ml/improve/round.py", "verdict", n, f"{d}/{n}.json"], check=True, env=env)
    print("\n".join(v[:330] for v in open(f"{d}/judge_{n}.txt", encoding="utf-8").read().splitlines() if " balanced  level 1: covers" in v or " strict    level 1: covers" in v))


if __name__ == "__main__":
    c = (sys.argv[1:] or [""])[0]
    if c in ("go", "judge", "resume") and os.name == "nt":  # no sleep of this PC until this ends (28 Dec 2026: it slept in the middle of a judging; with a rented machine that costs money). A closed lid still sleeps
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    if c == "destroy":
        destroy()
    elif c in ("check", "judge", "go", "resume") and len(sys.argv) > 2:
        S = spec(sys.argv[2])
        if c == "check":
            check(S)
        elif c == "resume":
            resume(S)
        elif c == "go":
            if S["where"] == "vast":
                if "--ok-dollars" not in sys.argv:
                    sys.exit("this costs money: --ok-dollars N, the sum that the user agreed to for this run")
                rent(S, float(sys.argv[sys.argv.index("--ok-dollars") + 1]))
            else:
                on_kaggle(S)
        if c == "judge" or c != "check" and S.get("judge", True):  # "judge": false in the spec: the chain fits the last layer on labels of guide v9, wrong for a run of v10
            judge(S)
    else:
        sys.exit(__doc__)
