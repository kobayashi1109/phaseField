#!/usr/bin/env python3
"""One-shot stage-C study of the shared GPU matrix-free operator.

Stages (all by default, in this order):
  baseline  Laplace CPU/GPU CG/PCG and Allen-Cahn CPU/GPU-resident runs with
            Kokkos::AUTO, plus the CPU/GPU operator probe in every run.
  team      GPU runs with PRISMS_PF_C_TEAM_SIZE = 128, 64, 32, 16.
  threads   CPU operator probe with DEAL_II_NUM_THREADS = 1 ... 32.
  ncu       Nsight Compute on one cell-kernel launch per team size
            (skipped automatically if ncu or counter permission is missing).

Every GPU run is checked against the CPU reference of the same refinement
(operator probe relative L2 and VTU comparison with the existing scripts).
Results: runs.csv (one row per run) and summary.md (tables to share).
Python 3 standard library only.
"""
import argparse
import csv
import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PARAM_DIR = Path(__file__).resolve().parent
LAPLACE_COMPARE = ROOT / "applications/laplace/compare_vtu_stdlib.py"
AC_COMPARE = ROOT / "applications/allen_cahn/explicit/compare_allen_cahn_vtu.py"

# mode -> (PRISMS_PF_D_GPU_CG, PRISMS_PF_D_JACOBI, PRISMS_PF_E_GPU_EXPLICIT)
MODES = {
    "laplace": {"cpu_cg": (0, 0, 0), "gpu_cg": (1, 0, 0),
                "cpu_pcg": (0, 1, 0), "gpu_pcg": (1, 1, 0)},
    "allen-cahn": {"cpu": (0, 0, 0), "gpu": (0, 0, 2)},
}
# GPU mode -> CPU reference mode of the same refinement
REFERENCE = {"gpu_cg": "cpu_cg", "gpu_pcg": "cpu_pcg", "gpu": "cpu"}
# GPU mode used for the team-size, thread and ncu stages
GPU_MODE = {"laplace": "gpu_cg", "allen-cahn": "gpu"}
# Application timing scope for the solver comparison
SOLVER_SCOPE = {"laplace": "Linear Solver", "allen-cahn": "Solve Blocks"}
PROBE_TOL = 1.0e-12

ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
TIMER_RE = re.compile(r"^\s*(?:\|-\s*)?(?P<name>\S.*?)\s+(?P<calls>\d+)\s+"
                      r"(?P<wall>\d+\.\d+)\s+(?P<cpu>\d+\.\d+)\s+"
                      r"(?P<pct>\d+\.\d+)%\s*$")
KV_RE = re.compile(r"(\w+)=(\S+)")
GPU_CG_RE = re.compile(r"\[GPU Native CG\] iterations:\s*(\d+)\s+residual:\s*(\S+)"
                       r"\s+converged:\s*(\d+)")
CPU_STEPS_RE = re.compile(r"Linear solve final residual\s*:\s*(\S+)\s+"
                          r"Linear steps:\s*(\d+)")
TIMER_PATH_RE = re.compile(r"^\[Timer\] (\S+) (\d+) (.+)$")


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print("[{}] {}".format(now(), msg), flush=True)


def cells_of(ref):
    return (2 ** ref) ** 2


def dofs_of(problem, ref):
    degree = 2 if problem == "laplace" else 1
    return (degree * 2 ** ref + 1) ** 2


def replace_setting(text, key, value, required=True):
    pattern = r"(?m)^(\s*set\s+{}\s*=)[^\r\n]*".format(re.escape(key))
    new, count = re.subn(pattern, lambda m: "{} {}".format(m.group(1), value), text)
    if count != 1 and (required or count != 0):
        raise ValueError("Expected one setting {!r}, found {}".format(key, count))
    return new


def make_prm(problem, ref):
    name = "laplace.prm" if problem == "laplace" else "allen_cahn.prm"
    prm = replace_setting((PARAM_DIR / name).read_text(), "global refinement", ref)
    if problem == "laplace":
        prm = replace_setting(prm, "max iterations", 10000)
    else:
        prm = replace_setting(prm, "max refinement", ref, required=False)
        prm = replace_setting(prm, "mesh adaptivity", "false")
    return prm


def to_number(text):
    clean = text.replace(",", "")
    for cast in (int, float):
        try:
            return cast(clean)
        except ValueError:
            pass
    return text


def find_files(directory, suffixes):
    """Files below directory, without following symbolic links."""
    found = []
    for base, _dirs, files in os.walk(str(directory), followlinks=False):
        found += [Path(base) / f for f in files if f.endswith(suffixes)]
    return sorted(found)


def parse_log(raw):
    """Extract timers, probe, launch configuration and solver iterations."""
    out = {"timers": {}, "probe": {}, "launch": {}, "timer_paths": []}
    for line in raw.splitlines():
        m = TIMER_PATH_RE.match(line)
        if m:
            out["timer_paths"].append([m.group(3).strip(), float(m.group(1)),
                                       int(m.group(2))])
            continue
        m = TIMER_RE.match(line)
        if m:
            out["timers"].setdefault(m.group("name").strip(), float(m.group("wall")))
            continue
        if line.startswith("[Probe]"):
            out["probe"] = {k: to_number(v) for k, v in KV_RE.findall(line)}
        elif line.startswith("[CPU MatrixFree]"):
            out["mf_tasks_reported"] = dict(KV_RE.findall(line)).get(
                "tasks_parallel_scheme", "")
        elif line.startswith("[GPU operator]") and not out["launch"]:
            out["launch"] = {k: to_number(v) for k, v in KV_RE.findall(line)}
        m = GPU_CG_RE.search(line)
        if m:
            out["iterations"] = int(m.group(1))
            out["residual"] = to_number(m.group(2))
            out["converged"] = int(m.group(3))
        m = CPU_STEPS_RE.search(line)
        if m and "iterations" not in out:
            out["iterations"] = int(m.group(2))
            out["residual"] = to_number(m.group(1))
    out["did_not_converge"] = "did not converge" in raw.lower()
    return out


def run_quiet(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, timeout=timeout)
        return p.stdout.strip()
    except Exception as exc:  # noqa: BLE001 - diagnostic only
        return "unavailable ({}: {})".format(type(exc).__name__, exc)


def find_ncu(explicit):
    candidates = [explicit] if explicit else []
    which = shutil.which("ncu")
    if which:
        candidates.append(which)
    for base in (os.environ.get("CUDA_HOME"), "/usr/local/cuda", "/opt/cuda/12.0"):
        if base:
            candidates.append(os.path.join(base, "bin", "ncu"))
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return os.path.abspath(c)
    return None


class Sweep:
    def __init__(self, args):
        self.a = args
        self.build = args.build_dir.resolve()
        self.out = args.out.resolve()
        self.results = []
        self.ncu = find_ncu(args.ncu) if "ncu" in args.stages else None
        self.ncu_disabled_reason = None

    # ------------------------------------------------------------------ setup
    def exe(self, problem):
        return self.build / problem / "main"

    def record_environment(self, label):
        dev = self.a.device
        lines = ["===== {} ({}) =====".format(label, now())]
        if label == "start":
            lines += [
                "host: " + socket.gethostname(),
                "python: " + sys.version.split()[0],
                "command: " + " ".join(sys.argv),
                "git HEAD: " + run_quiet(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
                "git branch: " + run_quiet(["git", "-C", str(ROOT), "branch",
                                            "--show-current"]),
                "git status (tracked):\n" + run_quiet(
                    ["git", "-C", str(ROOT), "status", "--short", "-uno"]),
                "nproc: " + run_quiet(["nproc"]),
                "lscpu:\n" + "\n".join(
                    l for l in run_quiet(["lscpu"]).splitlines()
                    if l.split(":")[0].strip() in (
                        "Model name", "Socket(s)", "Core(s) per socket",
                        "Thread(s) per core", "NUMA node(s)", "CPU max MHz")),
            ]
            cache = self.build / "core" / "CMakeCache.txt"
            if cache.is_file():
                keep = ("CMAKE_BUILD_TYPE", "CMAKE_CXX_FLAGS", "CMAKE_CXX_FLAGS_RELEASE",
                        "CMAKE_CXX_COMPILER", "deal.II_DIR", "Kokkos_DIR",
                        "PRISMS_PF_GPU")
                lines.append("CMakeCache (core):")
                for l in cache.read_text(errors="replace").splitlines():
                    if l.split(":")[0] in keep:
                        lines.append("  " + l)
        lines += [
            "loadavg: " + run_quiet(["cat", "/proc/loadavg"]),
            "nvidia-smi (device {}):\n".format(dev) + run_quiet(
                ["nvidia-smi", "-i", str(dev), "--query-gpu=index,name,driver_version,"
                 "pstate,clocks.sm,clocks.max.sm,clocks.mem,temperature.gpu,"
                 "utilization.gpu,memory.used,memory.total", "--format=csv"]),
            "compute apps (all GPUs):\n" + run_quiet(
                ["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,process_name,"
                 "used_memory", "--format=csv"]),
        ]
        with (self.out / "environment.txt").open("a") as f:
            f.write("\n".join(lines) + "\n\n")

    # ------------------------------------------------------------------- runs
    def run(self, stage, problem, ref, mode, team="AUTO", threads=None, run=1,
            probe=True, ncu=False, mf_tasks=None):
        threads = threads or self.a.threads
        tag = mode
        if team != "AUTO":
            tag += "_team{}".format(team)
        if stage == "threads":
            tag += "_t{}".format(threads)
        if mf_tasks:
            tag += "_mf_{}".format(mf_tasks)
        d = self.out / stage / problem / "ref{}".format(ref) / tag / "run{}".format(run)
        result_file = d / "result.json"
        if self.a.resume and result_file.is_file():
            res = json.loads(result_file.read_text())
            self.results.append(res)
            log("resume  {}".format(res["dir"]))
            return res
        d.mkdir(parents=True, exist_ok=True)
        (d / "parameters.prm").write_text(make_prm(problem, ref))

        cg, jacobi, explicit = MODES[problem][mode]
        env = dict(os.environ)
        # Make --device match the nvidia-smi index (CUDA's default order is
        # fastest-first, which need not agree with nvidia-smi).
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        env.update(self.a.extra_env)
        env.update({
            "DEAL_II_NUM_THREADS": str(threads),
            "CUDA_VISIBLE_DEVICES": str(self.a.device),
            "PRISMS_PF_C_GPU_VMULT": "0", "PRISMS_PF_C_GPU_VERIFY": "0",
            "PRISMS_PF_D_GPU_CG": str(cg), "PRISMS_PF_D_JACOBI": str(jacobi),
            "PRISMS_PF_E_GPU_EXPLICIT": str(explicit),
            "PRISMS_PF_C_TEAM_SIZE": str(team),
            "PRISMS_PF_C_PROBE": "1" if probe else "0",
            "PRISMS_PF_C_PROBE_REPEATS": str(self.a.probe_repeats),
            "PRISMS_PF_TIMER_PATHS": "1",
        })
        env.pop("PRISMS_PF_C_MF_TASKS", None)
        if mf_tasks:
            env["PRISMS_PF_C_MF_TASKS"] = mf_tasks
        cmd = [str(self.exe(problem)), "-i", "parameters.prm"]
        if ncu:
            cmd = [self.ncu, "--target-processes", "all",
                   "--kernel-name-base", "demangled",
                   "--kernel-name", "regex:.*SingleRankPortableOperator.*",
                   "--launch-skip", str(self.a.ncu_launch_skip), "--launch-count", "1",
                   "--set", "full", "--export", "profile", "--force-overwrite"] + cmd

        log("run     {}/{} ref{} {} team={} threads={} run{}{}".format(
            stage, problem, ref, mode, team, threads, run,
            " mf_tasks={}".format(mf_tasks) if mf_tasks else ""))
        start = time.time()
        with (d / "run.log").open("w") as f:
            try:
                returncode = subprocess.run(cmd, cwd=str(d), env=env, stdout=f,
                                            stderr=subprocess.STDOUT).returncode
            except OSError as exc:
                f.write("run_sweep.py: could not start {}: {}\n".format(cmd[0], exc))
                returncode = 127
        elapsed = time.time() - start
        raw = ANSI_RE.sub("", (d / "run.log").read_text(errors="replace"))
        parsed = parse_log(raw)

        res = {
            "dir": str(d.relative_to(self.out)), "stage": stage, "problem": problem,
            "ref": ref, "cells": cells_of(ref), "dofs": dofs_of(problem, ref),
            "mode": mode, "team": str(team), "threads": threads, "run": run,
            "returncode": returncode, "process_seconds": round(elapsed, 3),
            "timers": parsed["timers"], "probe": parsed["probe"],
            "launch": parsed["launch"], "timer_paths": parsed["timer_paths"],
            "mf_tasks": mf_tasks or "default",
            "mf_tasks_reported": parsed.get("mf_tasks_reported", ""),
            "iterations": parsed.get("iterations"),
            "residual": parsed.get("residual"), "converged": parsed.get("converged"),
            "vtu_check": "", "probe_check": "", "ncu": {},
        }
        if returncode != 0:
            res["status"] = "FAIL(exit {})".format(returncode)
        elif parsed["did_not_converge"] or parsed.get("converged") == 0:
            res["status"] = "NOCONV"
        else:
            res["status"] = "ok"

        if probe:
            rel = parsed["probe"].get("rel_l2")
            if isinstance(rel, (int, float)) and rel < PROBE_TOL:
                res["probe_check"] = "PASS"
            else:
                res["probe_check"] = "FAIL" if rel is not None else "MISSING"

        if ncu:
            res["ncu"] = self.collect_ncu(d, raw)

        # VTU check for run1 of every GPU configuration (the operator probe
        # checks every run).
        # mftasks: CPU modes are compared with the default-scheme CPU run too.
        if res["status"] == "ok" and run == 1 and (
                (mode in REFERENCE and stage in ("baseline", "team"))
                or stage == "mftasks"):
            res["vtu_check"] = self.compare_with_reference(d, problem, ref, mode)

        prune = (not self.a.keep_all_vtu) and (
            stage in ("threads", "ncu", "mftasks") or (stage == "team" and run > 1))
        if prune:
            for p in find_files(d, (".vtu", ".pvtu")):
                p.unlink()
            res["vtu_pruned"] = True

        result_file.write_text(json.dumps(res, indent=1, sort_keys=True))
        self.results.append(res)
        short = res["status"]
        if res["probe_check"]:
            short += " probe=" + res["probe_check"]
        if res["vtu_check"]:
            short += " vtu=" + res["vtu_check"]
        log("done    {:.1f} s  {}".format(elapsed, short))
        return res

    def reference_dir(self, problem, ref, cpu_mode):
        for r in self.results:
            if (r["problem"] == problem and r["ref"] == ref and r["mode"] == cpu_mode
                    and r["stage"] in ("baseline", "reference") and r["run"] == 1
                    and r["status"] == "ok"):
                return self.out / r["dir"]
        # No baseline CPU run in this sweep: run one reference now.
        res = self.run("reference", problem, ref, cpu_mode, probe=False)
        return self.out / res["dir"] if res["status"] == "ok" else None

    def compare_with_reference(self, gpu_dir, problem, ref, mode):
        cpu_dir = self.reference_dir(problem, ref, REFERENCE.get(mode, mode))
        if cpu_dir is None:
            return "NOREF"
        log_file = gpu_dir / "compare.log"
        if problem == "laplace":
            cpu_vtu = {p.name: p for p in find_files(cpu_dir, (".vtu",))}
            gpu_vtu = {p.name: p for p in find_files(gpu_dir, (".vtu",))}
            if not cpu_vtu or set(cpu_vtu) != set(gpu_vtu):
                log_file.write_text("VTU file sets differ: CPU={} GPU={}\n".format(
                    sorted(cpu_vtu), sorted(gpu_vtu)))
                return "FAIL"
            ok = True
            with log_file.open("w") as f:
                for name in sorted(cpu_vtu):
                    f.write("== {} vs {}\n".format(cpu_vtu[name], gpu_vtu[name]))
                    f.flush()
                    p = subprocess.run([sys.executable, str(LAPLACE_COMPARE),
                                        str(cpu_vtu[name]), str(gpu_vtu[name])],
                                       stdout=f, stderr=subprocess.STDOUT)
                    ok = ok and p.returncode == 0
            return "PASS" if ok else "FAIL"
        check = gpu_dir / "compare_check"
        check.mkdir(exist_ok=True)
        for name, target in (("cpu", cpu_dir), ("gpu", gpu_dir)):
            link = check / name
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(target)
        with log_file.open("w") as f:
            p = subprocess.run([sys.executable, str(AC_COMPARE), str(check)],
                               stdout=f, stderr=subprocess.STDOUT)
        return "PASS" if p.returncode == 0 else "FAIL"

    # -------------------------------------------------------------------- ncu
    def collect_ncu(self, d, raw):
        info = {}
        if "ERR_NVGPUCTRPERM" in raw:
            self.ncu_disabled_reason = (
                "ncu has no permission for GPU performance counters "
                "(ERR_NVGPUCTRPERM); an administrator must allow it")
            info["error"] = "ERR_NVGPUCTRPERM"
            return info
        rep = d / "profile.ncu-rep"
        if not rep.is_file():
            info["error"] = "no report (kernel not matched? see run.log)"
            return info
        for page in ("details", "raw"):
            with (d / "ncu_{}.csv".format(page)).open("w") as f:
                subprocess.run([self.ncu, "--import", str(rep), "--csv", "--page", page],
                               stdout=f, stderr=subprocess.STDOUT)
        try:
            with (d / "ncu_details.csv").open(newline="") as f:
                rows = list(csv.reader(f))
            head = next(i for i, r in enumerate(rows) if "Metric Name" in r)
            cols = rows[head]
            i_name = cols.index("Metric Name")
            i_unit = cols.index("Metric Unit")
            i_val = cols.index("Metric Value")
            for r in rows[head + 1:]:
                if len(r) > i_val and r[i_name] not in info:
                    info[r[i_name]] = [to_number(r[i_val]), r[i_unit]]
        except Exception as exc:  # noqa: BLE001
            info["details_error"] = "{}: {}".format(type(exc).__name__, exc)
        try:
            with (d / "ncu_raw.csv").open(newline="") as f:
                rows = [r for r in csv.reader(f) if r]
            head = next(i for i, r in enumerate(rows) if any("__" in c for c in r))
            names, values = rows[head], rows[-1]  # one profiled kernel
            stall_re = re.compile(
                r"^smsp__average_warps?_issue_stalled_(\w+?)_per_issue_active\.ratio$")
            stalls = {}
            for n, v in zip(names, values):
                m = stall_re.match(n)
                val = to_number(v)
                if m and isinstance(val, float):
                    stalls[m.group(1)] = val
            info["stalls"] = stalls
        except Exception as exc:  # noqa: BLE001
            info["raw_error"] = "{}: {}".format(type(exc).__name__, exc)
        with (d / "ncu_metrics.txt").open("w") as f:
            for k in sorted(info):
                f.write("{}: {}\n".format(k, info[k]))
        return info

    # ----------------------------------------------------------------- stages
    def stage_baseline(self):
        for problem in ("laplace", "allen-cahn"):
            for ref in self.refs(problem):
                for mode in MODES[problem]:
                    for run in range(1, self.a.repeats + 1):
                        self.run("baseline", problem, ref, mode, run=run)

    def stage_team(self):
        for problem in ("laplace", "allen-cahn"):
            for ref in self.refs(problem):
                for team in self.a.team_sizes:
                    for run in range(1, self.a.repeats + 1):
                        self.run("team", problem, ref, GPU_MODE[problem], team=team,
                                 run=run)

    def stage_threads(self):
        for problem in ("laplace", "allen-cahn"):
            ref = max(self.refs(problem))
            for threads in self.a.thread_list:
                for run in range(1, self.a.thread_repeats + 1):
                    self.run("threads", problem, ref, GPU_MODE[problem],
                             threads=threads, run=run)

    def stage_mftasks(self):
        for problem in ("laplace", "allen-cahn"):
            ref = max(self.refs(problem))
            for scheme in self.a.mf_tasks:
                for mode in MODES[problem]:
                    self.run("mftasks", problem, ref, mode, mf_tasks=scheme)

    def stage_ncu(self):
        if self.ncu is None:
            self.ncu_disabled_reason = "ncu executable not found (use --ncu PATH)"
            log("skip ncu: " + self.ncu_disabled_reason)
            return
        log("ncu: " + self.ncu)
        for problem in ("laplace", "allen-cahn"):
            ref = max(self.refs(problem))
            for team in ["AUTO"] + [t for t in self.a.team_sizes if t != "AUTO"]:
                if self.ncu_disabled_reason:
                    log("skip ncu: " + self.ncu_disabled_reason)
                    return
                self.run("ncu", problem, ref, GPU_MODE[problem], team=team,
                         probe=False, ncu=True)

    def refs(self, problem):
        return self.a.laplace_refs if problem == "laplace" else self.a.ac_refs

    def planned_runs(self):
        n = {}
        if "baseline" in self.a.stages:
            n["baseline"] = self.a.repeats * (4 * len(self.a.laplace_refs) +
                                              2 * len(self.a.ac_refs))
        if "team" in self.a.stages:
            n["team"] = self.a.repeats * len(self.a.team_sizes) * (
                len(self.a.laplace_refs) + len(self.a.ac_refs))
        if "threads" in self.a.stages:
            n["threads"] = 2 * len(self.a.thread_list) * self.a.thread_repeats
        if "mftasks" in self.a.stages:
            n["mftasks"] = 6 * len(self.a.mf_tasks)
        if "ncu" in self.a.stages:
            n["ncu"] = 2 * len(set(["AUTO"] + list(self.a.team_sizes)))
        return n

    # ---------------------------------------------------------------- driver
    def execute(self):
        self.out.mkdir(parents=True, exist_ok=True)
        for problem in ("laplace", "allen-cahn"):
            if not self.exe(problem).is_file():
                sys.exit("Missing executable {} (build with Makefile.gpu first)".format(
                    self.exe(problem)))
        free_gb = shutil.disk_usage(str(self.out)).free / 1e9
        log("results: {}".format(self.out))
        log("planned runs: {}  (free disk {:.0f} GB)".format(self.planned_runs(), free_gb))
        if free_gb < 30:
            log("WARNING: less than 30 GB free; consider --keep-all-vtu off "
                "(default) or a different --out")
        self.record_environment("start")
        stages = [("baseline", self.stage_baseline), ("team", self.stage_team),
                  ("threads", self.stage_threads), ("mftasks", self.stage_mftasks),
                  ("ncu", self.stage_ncu)]
        for name, fn in stages:
            if name in self.a.stages:
                log("===== stage {} =====".format(name))
                self.record_environment("before " + name)
                fn()
                self.write_outputs()
        self.record_environment("end")
        self.write_outputs()
        bad = self.problems()
        log("summary: {}".format(self.out / "summary.md"))
        if bad:
            log("{} run(s) need attention; see the top of summary.md".format(len(bad)))
            return 1
        log("all runs ok")
        return 0

    def problems(self):
        return [r for r in self.results
                if r["status"] != "ok" or r["probe_check"] in ("FAIL", "MISSING")
                or r["vtu_check"] in ("FAIL", "NOREF")]

    # ---------------------------------------------------------------- outputs
    def write_outputs(self):
        self.write_csv()
        (self.out / "summary.md").write_text(Summary(self).render())

    def write_csv(self):
        timer_names = sorted({k for r in self.results for k in r["timers"]})
        probe_keys = ["cpu_ms", "gpu_ms", "gpu_kernel_ms", "rel_l2", "max_abs",
                      "cpu_threads", "repeats"]
        cols = ["stage", "problem", "ref", "cells", "dofs", "mode", "team",
                "team_effective", "threads", "mf_tasks", "run", "status", "probe_check",
                "vtu_check", "iterations", "residual", "process_seconds"]
        with (self.out / "runs.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols + ["probe_" + k for k in probe_keys] +
                       ["timer:" + t for t in timer_names] + ["dir"])
            for r in self.results:
                row = [r.get(c, "") for c in cols]
                row[cols.index("team_effective")] = r["launch"].get("team_size", "")
                row += [r["probe"].get(k, "") for k in probe_keys]
                row += [r["timers"].get(t, "") for t in timer_names]
                row.append(r["dir"])
                w.writerow(row)


# --------------------------------------------------------------------- summary
def mean_sd(values):
    values = [v for v in values if isinstance(v, (int, float))]
    if not values:
        return None, None, 0
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return statistics.mean(values), sd, len(values)


def fmt(m, sd=None, digits=3):
    if m is None:
        return "-"
    if sd is None or sd == 0:
        return "{:.{d}f}".format(m, d=digits)
    return "{:.{d}f} ± {:.{d}f}".format(m, sd, d=digits)


def ratio(a, b, digits=2):
    if a is None or b is None or b == 0:
        return "-"
    return "{:.{d}f}".format(a / b, d=digits)


class Summary:
    def __init__(self, sweep):
        self.s = sweep
        self.r = [r for r in sweep.results if r["status"] == "ok"]

    def pick(self, **kw):
        out = []
        for r in self.r:
            if all((r.get(k) in v) if isinstance(v, (list, tuple, set)) else r.get(k) == v
                   for k, v in kw.items()):
                out.append(r)
        return out

    @staticmethod
    def timer(rows, name):
        return mean_sd([r["timers"].get(name) for r in rows])

    @staticmethod
    def probe(rows, key):
        return mean_sd([r["probe"].get(key) for r in rows])

    @staticmethod
    def checks(rows, key):
        return ",".join(sorted({r[key] for r in rows if r[key]})) or "-"

    def render(self):
        a = self.s.a
        L = ["# Stage-C GPU operator sweep", "",
             "- generated: {}".format(now()),
             "- results: `{}`".format(self.s.out),
             "- device: nvidia-smi index {} (CUDA_DEVICE_ORDER=PCI_BUS_ID), "
             "default CPU threads: {}".format(
                 a.device, a.threads),
             "- probe repetitions: {}, solver repeats: {}".format(
                 a.probe_repeats, a.repeats),
             "- GPU cell kernel(s) used: {}".format(
                 ", ".join(sorted({str(r["launch"].get("kernel")) for r in self.s.results
                                   if r["launch"].get("kernel")})) or "-"),
             "- extra environment: {}".format(
                 ", ".join("{}={}".format(k, v) for k, v in sorted(a.extra_env.items()))
                 or "none"),
             "- values: mean ± sample standard deviation over runs; "
             "see `environment.txt` and `runs.csv`", ""]
        L += self.section_checks()
        L += self.section_laplace()
        L += self.section_ac()
        L += self.section_probe()
        L += self.section_team()
        L += self.section_threads()
        L += self.section_mftasks()
        L += self.section_ncu()
        L += self.section_timer_tree()
        return "\n".join(L) + "\n"

    def section_checks(self):
        bad = self.s.problems()
        L = ["## 0. Checks", "",
             "- runs: {} (ok: {})".format(len(self.s.results), len(self.r)),
             "- probe check: CPU/GPU operator relative L2 < {:g}".format(PROBE_TOL),
             "- VTU check (run1 of each GPU configuration): existing compare scripts "
             "against the CPU run1 of the same refinement (Laplace rel. L2 < 1e-12, "
             "Allen-Cahn rel. L2 < 1e-7)", ""]
        if bad:
            L += ["**Needs attention:**", "", "| run | status | probe | VTU |",
                  "|---|---|---|---|"]
            for r in bad:
                L.append("| `{}` | {} | {} | {} |".format(
                    r["dir"], r["status"], r["probe_check"] or "-", r["vtu_check"] or "-"))
        else:
            L.append("All runs finished, all checks passed.")
        return L + [""]

    def section_laplace(self):
        rows = self.pick(stage="baseline", problem="laplace")
        if not rows:
            return []
        L = ["## 1. Laplace solver (baseline, AUTO), `Linear Solver` wall time [s]", "",
             "| Ref | Cells | DoFs | CPU CG | GPU CG | CG speedup | CPU PCG | GPU PCG | "
             "PCG speedup | Iter. CG (CPU/GPU) | Iter. PCG (CPU/GPU) |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        for ref in sorted({r["ref"] for r in rows}):
            t = {m: self.timer(self.pick(stage="baseline", problem="laplace", ref=ref,
                                         mode=m), "Linear Solver")
                 for m in MODES["laplace"]}
            it = {m: sorted({r["iterations"] for r in self.pick(
                stage="baseline", problem="laplace", ref=ref, mode=m)
                if r["iterations"] is not None}) for m in MODES["laplace"]}
            it = {m: ",".join(str(i) for i in v) or "-" for m, v in it.items()}
            L.append("| {} | {:,} | {:,} | {} | {} | {} | {} | {} | {} | {}/{} | {}/{} |"
                     .format(ref, cells_of(ref), dofs_of("laplace", ref),
                             fmt(*t["cpu_cg"][:2]), fmt(*t["gpu_cg"][:2]),
                             ratio(t["cpu_cg"][0], t["gpu_cg"][0]),
                             fmt(*t["cpu_pcg"][:2]), fmt(*t["gpu_pcg"][:2]),
                             ratio(t["cpu_pcg"][0], t["gpu_pcg"][0]),
                             it["cpu_cg"], it["gpu_cg"], it["cpu_pcg"], it["gpu_pcg"]))
        return L + [""]

    def section_ac(self):
        rows = self.pick(stage="baseline", problem="allen-cahn")
        if not rows:
            return []
        L = ["## 2. Allen-Cahn solver (baseline, AUTO), wall time [s]", "",
             "| Ref | Cells | DoFs | CPU Solve Blocks | GPU Solve Blocks | "
             "speedup incl. IC | CPU Explicit Solver | GPU Explicit Solver | "
             "Explicit speedup | GPU E1 RHS+InvM | E1 per step [ms] |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for ref in sorted({r["ref"] for r in rows}):
            cpu = self.pick(stage="baseline", problem="allen-cahn", ref=ref, mode="cpu")
            gpu = self.pick(stage="baseline", problem="allen-cahn", ref=ref, mode="gpu")
            cb, gb = self.timer(cpu, "Solve Blocks"), self.timer(gpu, "Solve Blocks")
            ce, ge = self.timer(cpu, "Explicit Solver"), self.timer(gpu, "Explicit Solver")
            e1 = self.timer(gpu, "E1 GPU RHS and InvM")
            step = None if e1[0] is None else e1[0] / 200 * 1e3
            L.append("| {} | {:,} | {:,} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                ref, cells_of(ref), dofs_of("allen-cahn", ref), fmt(*cb[:2]),
                fmt(*gb[:2]), ratio(cb[0], gb[0]), fmt(*ce[:2]), fmt(*ge[:2]),
                ratio(ce[0], ge[0]), fmt(*e1[:2]), fmt(step, digits=3)))
        return L + ["", "E1 per step assumes the 200 steps of `allen_cahn.prm`. "
                    "Solve Blocks includes the one-time initial condition "
                    "(VectorTools::interpolate on the CPU, about 1.9 s at ref10 in both "
                    "modes), so compare the solvers with `Explicit speedup` (both "
                    "include the f_tot postprocess on the CPU at the output steps).", ""]

    def section_probe(self):
        L = ["## 3. Operator probe (baseline, AUTO, default threads)", "",
             "CPU: `cell_loop` incl. zeroing (+ constraint copy for Laplace). "
             "GPU op: zero + kernel (+ constraints) + fence per call. "
             "GPU kernel: back-to-back launches, one fence. All runs of the refinement "
             "are pooled (probe runs after the solve in every mode).", "",
             "| Problem | Ref | Cells | n | CPU [ms] | GPU op [ms] | GPU kernel [ms] | "
             "CPU/GPU op | CPU/kernel | CPU [ns/cell] | kernel [ns/cell] | max rel. L2 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        found = False
        for problem in ("laplace", "allen-cahn"):
            rows = [r for r in self.pick(stage="baseline", problem=problem) if r["probe"]]
            for ref in sorted({r["ref"] for r in rows}):
                sub = [r for r in rows if r["ref"] == ref]
                c, g, k = (self.probe(sub, x) for x in ("cpu_ms", "gpu_ms", "gpu_kernel_ms"))
                cells = cells_of(ref)
                rel = max(r["probe"].get("rel_l2", float("nan")) for r in sub)
                L.append("| {} | {} | {:,} | {} | {} | {} | {} | {} | {} | {} | {} | {:.2e} |"
                         .format(problem, ref, cells, c[2], fmt(*c[:2], digits=4),
                                 fmt(*g[:2], digits=4), fmt(*k[:2], digits=4),
                                 ratio(c[0], g[0]), ratio(c[0], k[0]),
                                 fmt(None if c[0] is None else c[0] * 1e6 / cells, digits=2),
                                 fmt(None if k[0] is None else k[0] * 1e6 / cells, digits=2),
                                 rel))
                found = True
        return L + [""] if found else []

    def section_team(self):
        if not self.pick(stage="team"):
            return []
        L = ["## 4. Team-size sweep (vector_length = 1)", "",
             "AUTO rows are the baseline GPU runs (`gpu_cg` / `gpu`), or the team-stage "
             "AUTO runs when this sweep has no baseline. "
             "Solver scope: Laplace GPU CG `Linear Solver`, Allen-Cahn "
             "`E1 GPU RHS and InvM` (200 steps). vs AUTO < 1 means faster. "
             "Team = thread: one-cell-per-thread kernel (PRISMS_PF_C_KERNEL=thread).", "",
             "| Problem | Ref | Team | colors | n | GPU kernel [ms] | kernel [ns/cell] | "
             "vs AUTO | GPU op [ms] | Solver scope [s] | Iter. | probe | VTU |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
        for problem in ("laplace", "allen-cahn"):
            scope = "Linear Solver" if problem == "laplace" else "E1 GPU RHS and InvM"
            for ref in sorted({r["ref"] for r in self.pick(stage="team", problem=problem)}):
                auto = (self.pick(stage="baseline", problem=problem, ref=ref,
                                  mode=GPU_MODE[problem]) or
                        self.pick(stage="team", problem=problem, ref=ref, team="AUTO"))
                auto_k = self.probe(auto, "gpu_kernel_ms")[0]
                groups = [("AUTO", auto)] + [
                    (str(t), self.pick(stage="team", problem=problem, ref=ref, team=str(t)))
                    for t in self.s.a.team_sizes if t != "AUTO"]
                for team, rows in groups:
                    if not rows:
                        continue
                    eff = {r["launch"].get("team_size") for r in rows} - {None}
                    label = team if team != "AUTO" else "AUTO({})".format(
                        ",".join(str(e) for e in sorted(eff)) or "?")
                    if {r["launch"].get("kernel") for r in rows} == {"thread"}:
                        label = "thread"
                    k = self.probe(rows, "gpu_kernel_ms")
                    g = self.probe(rows, "gpu_ms")
                    sv = self.timer(rows, scope)
                    its = ",".join(str(i) for i in sorted(
                        {r["iterations"] for r in rows if r["iterations"] is not None}))
                    colors = ",".join(str(c) for c in sorted(
                        {r["launch"].get("colors") for r in rows} - {None})) or "-"
                    L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |"
                             .format(problem, ref, label, colors, k[2],
                                     fmt(*k[:2], digits=4),
                                     fmt(None if k[0] is None else
                                         k[0] * 1e6 / cells_of(ref), digits=2),
                                     ratio(k[0], auto_k, 3), fmt(*g[:2], digits=4),
                                     fmt(*sv[:2]), its or "-",
                                     self.checks(rows, "probe_check"),
                                     self.checks(rows, "vtu_check")))
        return L + [""]

    def section_threads(self):
        if not self.pick(stage="threads"):
            return []
        L = ["## 5. CPU thread scaling of the operator probe (DEAL_II_NUM_THREADS)", "",
             "| Problem | Ref | Threads | reported | CPU [ms] | CPU [ns/cell] | "
             "speedup vs 1 | efficiency | GPU kernel [ms] |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for problem in ("laplace", "allen-cahn"):
            rows = self.pick(stage="threads", problem=problem)
            if not rows:
                continue
            ref = rows[0]["ref"]
            base = self.probe([r for r in rows if r["threads"] == 1], "cpu_ms")[0]
            for th in sorted({r["threads"] for r in rows}):
                sub = [r for r in rows if r["threads"] == th]
                c = self.probe(sub, "cpu_ms")
                k = self.probe(sub, "gpu_kernel_ms")
                rep = ",".join(sorted({str(r["probe"]["cpu_threads"]) for r in sub
                                       if "cpu_threads" in r["probe"]})) or "-"
                sp = None if (base is None or c[0] is None) else base / c[0]
                L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    problem, ref, th, rep, fmt(*c[:2], digits=4),
                    fmt(None if c[0] is None else c[0] * 1e6 / cells_of(ref), digits=2),
                    fmt(sp, digits=2), fmt(None if sp is None else sp / th, digits=2),
                    fmt(*k[:2], digits=4)))
        L += [""] + self.threads_setup_table()
        return L + [""]

    # Full application runs of the thread stage: CPU-side sections that do
    # not depend on the operator kernel (paths from PRISMS_PF_TIMER_PATHS).
    SETUP_COLUMNS = [
        ("Init", "Problem > Init"),
        ("Mesh", "Problem > Init > Mesh"),
        ("DoFHandlers", "Problem > Init > DoFHandlers"),
        ("Constraints", "Problem > Init > Constraints"),
        ("MF CPU Shared", "Problem > Init > MatrixFree > MatrixFree CPU Shared"),
        ("MF CPU Generic", "Problem > Init > MatrixFree > MatrixFree CPU Generic"),
        ("MF Portable", "Problem > Init > MatrixFree > MatrixFree Portable"),
        ("InvM", "Problem > Init > InvM"),
        ("Initial Condition",
         "Problem > Solve Increment > Solve Blocks > Initial Condition"),
        ("Output", "Problem > Solve Increment > Output"),
    ]

    def threads_setup_table(self):
        rows = [r for r in self.pick(stage="threads") if r.get("timer_paths")]
        if not rows:
            return []
        L = ["Setup and other CPU-side sections of the same runs (GPU mode, "
             "mean wall time [s]):", "",
             "| Problem | Ref | Threads | " +
             " | ".join(c[0] for c in self.SETUP_COLUMNS) + " |",
             "|---|---:|---:|" + "---:|" * len(self.SETUP_COLUMNS)]
        for problem in ("laplace", "allen-cahn"):
            sub = [r for r in rows if r["problem"] == problem]
            for th in sorted({r["threads"] for r in sub}):
                runs = [r for r in sub if r["threads"] == th]
                vals = []
                for _, path in self.SETUP_COLUMNS:
                    v = [x[1] for r in runs for x in r["timer_paths"] if x[0] == path]
                    vals.append(statistics.mean(v) if v else None)
                L.append("| {} | {} | {} | {} |".format(
                    problem, runs[0]["ref"], th, " | ".join(fmt(v) for v in vals)))
        return L

    def section_timer_tree(self):
        """Full timer tree (PRISMS_PF_TIMER_PATHS) at the largest refinement."""
        L = []
        for problem in ("laplace", "allen-cahn"):
            rows = [r for r in self.r if r["problem"] == problem and r.get("timer_paths")
                    and r["stage"] in ("baseline", "reference")]
            if not rows:
                continue
            ref = max(r["ref"] for r in rows)
            rows = [r for r in rows if r["ref"] == ref]
            modes = [m for m in MODES[problem] if any(r["mode"] == m for r in rows)]
            order = []
            for r in rows:
                for key, _, _ in r["timer_paths"]:
                    if key not in order:
                        order.append(key)
            children = {}
            for key in order:
                parent = key.rsplit(" > ", 1)[0] if " > " in key else ""
                children.setdefault(parent, []).append(key)

            def mean_of(mode, key, index):
                vals = [v[index] for r in rows if r["mode"] == mode
                        for v in ([x for x in r["timer_paths"] if x[0] == key] or [None])
                        if v is not None]
                return statistics.mean(vals) if vals else None

            def walls(key):
                return [mean_of(m, key, 1) for m in modes]

            if not L:
                L = ["## 7. Timer tree at the largest refinement (mean wall time [s])", "",
                     "From `PRISMS_PF_TIMER_PATHS=1`. `(untimed)` = parent minus its "
                     "timed children. Rows below 1 ms in every mode are omitted. `calls` "
                     "lists one value per mode (in column order) when the modes differ.",
                     ""]
            L += ["### {} ref{} ({} cells)".format(problem, ref, "{:,}".format(cells_of(ref))),
                  "", "| Section | calls | " + " | ".join(modes) + " |",
                  "|---|---:|" + "---:|" * len(modes)]

            def emit(key, depth):
                w = walls(key)
                # Calls per mode; one number when every mode agrees.
                calls = [mean_of(m, key, 2) for m in modes]
                calls = ["-" if c is None else str(int(round(c))) for c in calls]
                if len(set(c for c in calls if c != "-")) <= 1:
                    calls = next((c for c in calls if c != "-"), "-")
                else:
                    calls = " / ".join(calls)
                if depth <= 1 or max(x or 0 for x in w) >= 1e-3:
                    L.append("| {}{} | {} | {} |".format(
                        "· " * depth, key.rsplit(" > ", 1)[-1], calls,
                        " | ".join(fmt(x) for x in w)))
                kids = children.get(key, [])
                for k in kids:
                    emit(k, depth + 1)
                if kids:
                    rest = []
                    for i, m in enumerate(modes):
                        parts = [walls(k)[i] for k in kids]
                        rest.append(None if w[i] is None else
                                    w[i] - sum(x for x in parts if x is not None))
                    if max(abs(x or 0) for x in rest) >= 1e-3:
                        L.append("| {}(untimed in {}) | | {} |".format(
                            "· " * (depth + 1), key.rsplit(" > ", 1)[-1],
                            " | ".join(fmt(x) for x in rest)))

            for root in children.get("", []):
                emit(root, 0)
            L.append("")
        return L

    def path_sum(self, rows, suffix):
        """Mean over runs of the summed wall time of sections whose path ends
        with suffix (e.g. every Compute Operator wherever it is nested)."""
        vals = []
        for r in rows:
            hits = [x[1] for x in r.get("timer_paths", [])
                    if x[0] == suffix or x[0].endswith(" > " + suffix)]
            if hits:
                vals.append(sum(hits))
        return statistics.mean(vals) if vals else None

    def section_mftasks(self):
        if not self.pick(stage="mftasks"):
            return []
        L = ["## 6b. CPU MatrixFree task scheme (`PRISMS_PF_C_MF_TASKS`, "
             "{} threads), wall time [s]".format(self.s.a.threads), "",
             "`default` = baseline runs (partition_partition). `operator` sums every "
             "`Compute Operator` section (GPU modes: the remaining CPU calls). `vtu`: "
             "GPU modes against the default CPU run as usual; CPU modes against the "
             "default CPU run of the same mode.", "",
             "| Problem | Ref | Mode | Scheme | reported | Init | MF CPU Shared | "
             "MF CPU Generic | solver | operator | Output | Problem | CPU probe [ms] "
             "| vtu |",
             "|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for problem in ("laplace", "allen-cahn"):
            rows = self.pick(stage="mftasks", problem=problem)
            if not rows:
                continue
            ref = rows[0]["ref"]
            schemes = ["default"] + [s for s in self.s.a.mf_tasks]
            solver = "Linear Solver" if problem == "laplace" else "Explicit Solver"
            for mode in MODES[problem]:
                for scheme in schemes:
                    if scheme == "default":
                        sub = [r for r in self.r if r["problem"] == problem
                               and r["ref"] == ref and r["mode"] == mode
                               and r["stage"] in ("baseline", "reference")]
                    else:
                        sub = [r for r in rows if r["mode"] == mode
                               and r.get("mf_tasks") == scheme]
                    if not sub:
                        continue
                    L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | "
                             "{} | {} | {} |".format(
                        problem, ref, mode, scheme,
                        ",".join(sorted({r.get("mf_tasks_reported") or "-"
                                         for r in sub})),
                        fmt(self.path_sum(sub, "Problem > Init")),
                        fmt(self.path_sum(sub, "MatrixFree CPU Shared")),
                        fmt(self.path_sum(sub, "MatrixFree CPU Generic")),
                        fmt(self.path_sum(sub, solver)),
                        fmt(self.path_sum(sub, "Compute Operator")),
                        fmt(self.path_sum(sub, "Problem > Solve Increment > Output")),
                        fmt(self.path_sum(sub, "Problem")),
                        fmt(self.probe(sub, "cpu_ms")[0], digits=4),
                        ",".join(sorted({r.get("vtu_check") or "-" for r in sub}))))
        return L + [""]

    NCU_KEYS = [
        ("Duration", "Duration"), ("Block Size", "Block"),
        ("Registers Per Thread", "Regs"), ("Theoretical Occupancy", "Theo. occ."),
        ("Achieved Occupancy", "Ach. occ."),
        ("Avg. Active Threads Per Warp", "Active thr./warp"),
        ("Avg. Not Predicated Off Threads Per Warp", "Not-pred. thr./warp"),
        ("Memory Throughput", "Mem. thr."), ("DRAM Throughput", "DRAM thr."),
        ("L1/TEX Hit Rate", "L1 hit"), ("L2 Hit Rate", "L2 hit"),
        ("Compute (SM) Throughput", "SM thr."),
        ("Warp Cycles Per Issued Instruction", "Cycles/issue"),
    ]

    def section_ncu(self):
        rows = [r for r in self.s.results if r["stage"] == "ncu"]
        if not rows and not self.s.ncu_disabled_reason:
            return []
        L = ["## 6. Nsight Compute (one cell-kernel launch, `--set full`)", ""]
        if self.s.ncu_disabled_reason:
            L += ["ncu skipped: " + self.s.ncu_disabled_reason, ""]
        if not rows:
            return L
        L += ["| Problem | Ref | Team | " + " | ".join(h for _, h in self.NCU_KEYS) +
              " | top stalls (per issue) |",
              "|---|---:|---|" + "---:|" * len(self.NCU_KEYS) + "---|"]
        for r in rows:
            n = r["ncu"]
            if "error" in n:
                L.append("| {} | {} | {} | {} |".format(
                    r["problem"], r["ref"], r["team"], "error: " + n["error"]))
                continue
            cells = []
            for key, _ in self.NCU_KEYS:
                v = n.get(key)
                cells.append("-" if v is None else "{} {}".format(
                    v[0] if not isinstance(v[0], float) else "{:g}".format(v[0]),
                    v[1]).strip())
            stalls = sorted(n.get("stalls", {}).items(), key=lambda x: -x[1])[:4]
            L.append("| {} | {} | {} | {} | {} |".format(
                r["problem"], r["ref"], r["team"], " | ".join(cells),
                ", ".join("{} {:.2f}".format(k, v) for k, v in stalls) or "-"))
        L += ["", "Per-run files: `ncu/<problem>/ref*/<mode>_team*/run1/` "
              "(`profile.ncu-rep`, `ncu_details.csv`, `ncu_raw.csv`, `ncu_metrics.txt`).",
              ""]
        return L


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true",
                   help="small smoke test of every stage (minutes)")
    p.add_argument("--stages", nargs="+", default=["baseline", "team", "threads", "ncu"],
                   choices=["baseline", "team", "threads", "mftasks", "ncu"])
    p.add_argument("--laplace-refs", type=int, nargs="+")
    p.add_argument("--ac-refs", type=int, nargs="+")
    p.add_argument("--repeats", type=int)
    p.add_argument("--team-sizes", nargs="+",
                   help="threads per cell team (positive integers or AUTO)")
    p.add_argument("--thread-list", type=int, nargs="+")
    p.add_argument("--thread-repeats", type=int)
    p.add_argument("--probe-repeats", type=int)
    p.add_argument("--mf-tasks", nargs="+",
                   default=["none", "partition_color", "color"],
                   choices=["none", "partition_partition", "partition_color", "color"],
                   help="CPU MatrixFree task schemes of the mftasks stage "
                        "(PRISMS_PF_C_MF_TASKS; baseline = partition_partition)")
    p.add_argument("--threads", type=int, default=32, help="default CPU threads")
    p.add_argument("--device", default="0",
                   help="GPU index as shown by nvidia-smi (CUDA_VISIBLE_DEVICES, "
                        "with CUDA_DEVICE_ORDER=PCI_BUS_ID)")
    p.add_argument("--build-dir", type=Path, default=ROOT / "build/gpu")
    p.add_argument("--out", type=Path, help="results directory (default: new one "
                   "under BUILD_DIR/runs)")
    p.add_argument("--resume", action="store_true",
                   help="reuse finished runs (result.json) in an existing --out")
    p.add_argument("--keep-all-vtu", action="store_true",
                   help="do not delete VTU files of thread/ncu runs and of passing "
                        "team-sweep repeats run2+")
    p.add_argument("--ncu", help="path to Nsight Compute CLI (default: search)")
    p.add_argument("--ncu-launch-skip", type=int, default=20)
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                   help="extra environment for every run, e.g. PRISMS_PF_C_COLORING=1 "
                        "(repeatable)")
    a = p.parse_args()

    quick = {"laplace_refs": [5, 6], "ac_refs": [7, 8], "repeats": 1,
             "team_sizes": [64, 32], "thread_list": [1, 32], "thread_repeats": 1,
             "probe_repeats": 100}
    full = {"laplace_refs": [5, 6, 7, 8, 9], "ac_refs": [7, 8, 9, 10], "repeats": 3,
            "team_sizes": [128, 64, 32, 16], "thread_list": [1, 2, 4, 8, 16, 32],
            "thread_repeats": 1, "probe_repeats": 500}
    for key, value in (quick if a.quick else full).items():
        if getattr(a, key) is None:
            setattr(a, key, value)
    if a.repeats < 1 or a.thread_repeats < 1 or a.probe_repeats < 1 or a.threads < 1:
        p.error("repeat and thread counts must be positive")
    teams = []
    for t in a.team_sizes:
        t = str(t).upper() if str(t).upper() == "AUTO" else str(t)
        if t != "AUTO" and not (t.isdigit() and int(t) > 0):
            p.error("--team-sizes accepts positive integers or AUTO, not {!r}".format(t))
        teams.append(t)
    a.team_sizes = teams
    managed = {"DEAL_II_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "PRISMS_PF_C_GPU_VMULT",
               "PRISMS_PF_C_GPU_VERIFY", "PRISMS_PF_D_GPU_CG", "PRISMS_PF_D_JACOBI",
               "PRISMS_PF_E_GPU_EXPLICIT", "PRISMS_PF_C_TEAM_SIZE", "PRISMS_PF_C_PROBE",
               "PRISMS_PF_C_PROBE_REPEATS", "PRISMS_PF_TIMER_PATHS",
               "PRISMS_PF_C_MF_TASKS"}
    a.extra_env = {}
    for item in a.env:
        key, sep, value = item.partition("=")
        if not sep or not key:
            p.error("--env expects KEY=VALUE, not {!r}".format(item))
        if key in managed:
            p.error("{} is set by the sweep itself; use the matching option".format(key))
        a.extra_env[key] = value
    if a.out is None:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        a.out = a.build_dir / "runs" / "sweep_{}{}".format("quick_" if a.quick else "",
                                                          stamp)
    elif a.out.exists() and not a.resume and any(a.out.iterdir()):
        p.error("--out {} is not empty; add --resume to continue it".format(a.out))
    return Sweep(a).execute()


if __name__ == "__main__":
    sys.exit(main())
