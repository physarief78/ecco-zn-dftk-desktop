# Read-only parser for the B5 job logs: production jobs and memory tests (logs/b5/jobs), the
# solver-trial logs of the 2026-11-20 copy, and the logs of logs/b5_trials (mixer and seed trials of
# 2026-12-02, fixed-spin-moment continuation runs of 2026-12-03 to 12-05). Splits each log into
# launch sections and extracts per-step wall time, LOBPCG iterations (Diag), max RSS, free RAM, joint
# residuals and FSM Fermi-level splits, plus section-level start/end/status. Writes CSVs into the
# output folder given as argument.
import csv, glob, os, re, sys
from datetime import datetime, timedelta

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LOGS = os.path.join(REPO_ROOT, "logs")
PROD = os.path.join(LOGS, "b5", "jobs")
B5TRIALS = os.path.join(LOGS, "b5_trials")
TRIAL = os.path.join(LOGS, "solver_trials")
OUT = sys.argv[1]

ts_re = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?)")
def ts(s):
    m = ts_re.search(s)
    return datetime.fromisoformat(m.group(1)[:26]) if m else None

row_re = re.compile(r"^\s*(\d+)\s+(-\d+\.\d+)\s+.*\s(\d+(?:\.\d+)?)(ms|s|min|h)\s*$")
UNIT = {"ms": 1e-3, "s": 1.0, "min": 60.0, "h": 3600.0}

def read_lines(path):
    raw = open(path, "rb").read()
    enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
    return raw.decode(enc, errors="replace").splitlines()

def new_section(source, path, launch=None):
    return dict(source=source, log=os.path.basename(path), launch=launch, begin=None, begin_free=None,
                start=None, cell=None, mesh=None, nk=None, nsym=None, fft=None, N=None, steps=[],
                verify_steps=[], status=None, finish=None, maxrss=None, stalled=False, oom=False,
                job=None, warm=None, resume=False, afm=False, heap=None, phase="scf", mixing="",
                elapsed=None, tag="", point=None, nblocks=0)

def step_line(cur, ln):
    """Per-step lines shared by the job and FSM logs. Returns True if the line was used."""
    tgt = cur["steps"] if cur["phase"] == "scf" else cur["verify_steps"]
    if ln.startswith("RSS_GiB"):
        if tgt: tgt[-1]["rss"] = float(ln.split()[1])
    elif ln.startswith("STEP_WALL_S"):
        p = ln.split()
        if tgt and tgt[-1].get("wall") is None:
            tgt[-1]["wall"] = float(p[1]); tgt[-1]["free"] = float(p[3])
    elif ln.startswith("JOINT_RES"):
        m = re.search(r"density=([\d.eE+-]+) Hubbard=([\d.eE+-]+)", ln)
        if m and cur["steps"]:
            cur["steps"][-1]["rho"] = float(m.group(1)); cur["steps"][-1]["hub"] = float(m.group(2))
    elif ln.startswith("FSM_DIAG"):
        m = re.search(r"deF=([\d.eE+-]+)", ln)
        if m and cur["steps"]: cur["steps"][-1]["deF"] = float(m.group(1))
    elif ln.startswith("KBLOCK_START"):
        cur["nblocks"] += 1
    else:
        m = row_re.match(ln)
        if not m:
            return False
        tok = ln.split()
        tgt.append(dict(n=int(tok[0]), E=float(tok[1]), dtime=float(m.group(3)) * UNIT[m.group(4)],
                        diag=float(tok[-2]), Mabs=float(tok[-4]), M=float(tok[-5]), lrho=float(tok[-6]),
                        wall=None, point=cur["point"], blocks=cur["nblocks"]))
        cur["nblocks"] = 0
    return True

def parse(path, source):
    sections, cur = [], None
    for ln in read_lines(path):
        if ln.startswith("#### ") or ln.startswith("LAUNCH "):
            if cur is not None and (cur["start"] is not None or cur["steps"]):
                sections.append(cur)
            cur = new_section(source, path, ts(ln) if ln.startswith("#### ") else None)
            if "heap-size-hint" in ln:
                cur["heap"] = re.search(r"--heap-size-hint=(\S+)", ln).group(1)
            continue
        if cur is None:
            cur = new_section(source, path)
        if ln.startswith("B5_BEGIN") or ln.startswith("TRIAL_BEGIN"):
            cur["begin"] = ts(ln)
            m = re.search(r"free_GiB=([\d.]+)", ln)
            if m: cur["begin_free"] = float(m.group(1))
        elif ln.startswith("START "):
            cur["start"] = ts(ln)
            for key, pat in [("job", r"id=(\S+)"), ("cell", r"cell=(\S+)"), ("mesh", r"mesh=(\S+)"),
                             ("nk", r"nk=(\d+)"), ("nsym", r"nsym=(\d+)"), ("N", r"N=([\d.]+)")]:
                m = re.search(pat, ln)
                if m: cur[key] = m.group(1)
            m = re.search(r"fft=\((\d+), (\d+), (\d+)\)", ln)
            if m: cur["fft"] = "x".join(m.groups())
        elif ln.startswith("WARM_START"):
            cur["warm"] = ln.split()[1][:60]
        elif ln.startswith("CHECKPOINT_RESUME"):
            cur["resume"] = True
        elif ln.startswith("AFM_TRANSLATION"):
            cur["afm"] = True
        elif ln.startswith("MIXING "):
            cur["mixing"] = ln[7:].strip()
        elif ln.startswith("VERIFY_STANDARD_SCF"):
            cur["phase"] = "verify"
        elif ln.startswith("JOB_DONE"):
            cur["status"] = re.search(r"status=(\S+)", ln).group(1)
            m = re.search(r"elapsed_s=([\d.]+)", ln)
            if m: cur["elapsed"] = float(m.group(1))
        elif ln.startswith("FINISH"):
            cur["finish"] = ts(ln)
            m = re.search(r"maxrss_GiB=([\d.]+)", ln)
            if m: cur["maxrss"] = float(m.group(1))
            if cur["status"] is None: cur["status"] = "passed"
        elif "SCF stalled" in ln:
            cur["stalled"] = True
        elif "OutOfMemoryError" in ln:
            cur["oom"] = True
        else:
            step_line(cur, ln)
    if cur is not None and (cur["start"] is not None or cur["steps"]):
        sections.append(cur)
    for s in sections:
        if (s["job"] or "").startswith("memtest_"):
            s["source"] = "memtest"
    return sections

# nk of the FSM runs (their logs have no START line): the number of k-blocks per step where
# gc_kblocks prints them; the c28 test runs (tag c28_k1*) use one k-point, nk = 2
def fsm_nk(sec):
    blocks = {r["blocks"] for r in sec["steps"] if r["blocks"] > 0}
    return max(blocks) if blocks else (2 if "_k1" in sec["tag"] else None)

def parse_fsm(path):
    """One section per FSM run; every step carries its FSM point (0 = unconstrained release)."""
    cur = new_section("fsm", path)
    last_mark, free_ok, ended = None, None, False
    for ln in read_lines(path):
        if ln.startswith("FSM_BEGIN"):
            cur["begin"] = cur["launch"] = cur["start"] = last_mark = ts(ln)
            cur["job"] = re.search(r"job=(\S+)", ln).group(1)
            cur["tag"] = re.search(r"tag=(\S+)", ln).group(1)
            cur["cell"] = cur["job"].split("_")[0]
            cur["mesh"] = "kA" if "_kA_" in cur["job"] else cur["job"].split("_")[2]
            m = re.search(r"free_GiB=([\d.]+)", ln)
            if m: cur["begin_free"] = float(m.group(1))
        elif ln.startswith("FSM_SETTINGS"):
            m = re.search(r"mixing=(\S+?\(.*?\))", ln)
            if m: cur["mixing"] = m.group(1)
        elif ln.startswith("WARM_START"):
            cur["warm"] = ln.split()[1][:60]
        elif ln.startswith("==== FSM_POINT"):
            cur["point"] = int(ln.split()[2]); last_mark = ts(ln) or last_mark; cur["nblocks"] = 0
        elif ln.startswith("==== FREE_CHECK"):
            cur["point"] = 0; cur["nblocks"] = 0
        elif ln.startswith("FREE_CHECK_RESULT"):
            free_ok = "converged=true" in ln
        elif ln.startswith("FSM_END"):
            cur["finish"] = ts(ln); ended = True
            m = re.search(r"maxrss_GiB=([\d.]+)", ln)
            if m: cur["maxrss"] = float(m.group(1))
        else:
            step_line(cur, ln)
    cur["status"] = "passed" if (ended and free_ok) else ("failed" if ended else "killed/none")
    if not cur["mixing"]:
        cur["mixing"] = "LdosMixing() default"
    cur["last_mark"] = last_mark
    cur["nk"] = fsm_nk(cur)
    return [cur]

allsec = []
for f in sorted(glob.glob(os.path.join(PROD, "*.log"))):
    allsec += parse(f, "production")
for f in sorted(glob.glob(os.path.join(TRIAL, "*solver_trial*.log"))):
    allsec += parse(f, "trial")
for f in sorted(glob.glob(os.path.join(B5TRIALS, "trial_*.log"))):
    allsec += parse(f, "trial2")
for f in sorted(glob.glob(os.path.join(B5TRIALS, "converge_*.log")) + glob.glob(os.path.join(B5TRIALS, "c28_*.log"))):
    allsec += parse_fsm(f)

def section_end(s):
    """FINISH (or FSM_END) if logged; else launch + JOB_DONE elapsed; else start + logged step times."""
    if s["finish"] is not None:
        return s["finish"]
    if s["elapsed"] is not None and s["launch"] is not None:
        return s["launch"] + timedelta(seconds=s["elapsed"])
    if s["source"] == "fsm":
        # steps after the last timestamped point header
        t = s["last_mark"]; pt = s["steps"][-1]["point"] if s["steps"] else None
        return t + timedelta(seconds=sum(r["dtime"] for r in s["steps"] if r["point"] == pt))
    if s["start"] is None:
        return None
    # SCF steps: logged wall time; verification steps: DFTK's step time (the first STEP_WALL_S of a
    # verification counts from the start of the job in the logs of December 2026)
    return s["start"] + timedelta(seconds=sum(r["wall"] if r.get("wall") is not None else r["dtime"] for r in s["steps"])
                                  + sum(r["dtime"] for r in s["verify_steps"]))

os.makedirs(OUT, exist_ok=True)
med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
with open(os.path.join(OUT, "sections.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["source", "log", "job", "cell", "mesh", "nk", "nsym", "fft", "N", "afm", "resume", "heap",
                "launch", "begin", "start", "end", "setup_s", "nsteps", "nverify", "sum_wall_s", "step1_s",
                "mean_wall_2on", "median_wall_2on", "mean_diag_2on", "diag1", "maxrss_last", "maxrss_finish",
                "begin_free", "min_free", "median_free", "status", "stalled", "oom", "last_rho", "last_hub",
                "mixing", "tag", "first_verify_rho"])
    for s in allsec:
        st = s["steps"]; walls = [r["wall"] for r in st if r.get("wall") is not None]
        later = [r for r in st[1:] if r.get("wall") is not None]
        frees = [r["free"] for r in st + s["verify_steps"] if r.get("free") is not None]
        rss = [r["rss"] for r in st + s["verify_steps"] if r.get("rss") is not None]
        end = section_end(s)
        s["end"] = end
        w.writerow([s["source"], s["log"], s["job"], s["cell"], s["mesh"], s["nk"], s["nsym"], s["fft"], s["N"],
                    s["afm"], s["resume"], s["heap"], s["launch"], s["begin"], s["start"], end,
                    (s["start"] - s["launch"]).total_seconds() if (s["start"] and s["launch"]) else "",
                    len(st), len(s["verify_steps"]), round(sum(walls), 1), st[0]["wall"] if st else "",
                    round(sum(r["wall"] for r in later) / len(later), 1) if later else "",
                    med([r["wall"] for r in later]),
                    round(sum(r["diag"] for r in later) / len(later), 2) if later else "",
                    st[0]["diag"] if st else "",
                    rss[-1] if rss else "", s["maxrss"] or "", s["begin_free"] or "",
                    min(frees) if frees else "", med(frees), s["status"] or ("oom" if s["oom"] else "killed/none"),
                    s["stalled"], s["oom"], st[-1].get("rho") if st else "", st[-1].get("hub") if st else "",
                    s["mixing"], s["tag"], 10 ** s["verify_steps"][0]["lrho"] if s["verify_steps"] else ""])
with open(os.path.join(OUT, "steps.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["source", "log", "sec", "job", "cell", "mesh", "nk", "afm", "phase", "n", "wall", "dtime", "diag",
                "rss", "free", "rho", "hub", "M", "E", "Mabs", "lrho", "point", "deF", "blocks", "mixing", "tag"])
    for i, s in enumerate(allsec):
        for ph, st in (("scf", s["steps"]), ("verify", s["verify_steps"])):
            for r in st:
                w.writerow([s["source"], s["log"], i, s["job"], s["cell"], s["mesh"], s["nk"], s["afm"], ph, r["n"],
                            r.get("wall"), r["dtime"], r["diag"], r.get("rss"), r.get("free"), r.get("rho"),
                            r.get("hub"), r["M"], r["E"], r["Mabs"], r["lrho"], r["point"], r.get("deF"), r["blocks"],
                            s["mixing"], s["tag"]])
print(len(allsec), "sections")
