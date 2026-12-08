#!/usr/bin/env python3
"""Show the progress of a sweep started with run_all_s73.sh / run_sweep.py.

    python3 benchmarks/gpu/check_progress.py sweep_thread.log
    python3 benchmarks/gpu/check_progress.py          # newest sweep*.log here

Reads only the log (and build.log while building); changes nothing.
Python 3 standard library only.
"""
import ast
import datetime
import os
from pathlib import Path
import re
import subprocess
import sys

STAMP_RE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] (.*)$")
DONE_RE = re.compile(r"^done\s+([0-9.]+) s\s+(.*)$")
RUN_RE = re.compile(r"^run\s+(\S+) (.*)$")


def sh(cmd):
    try:
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              universal_newlines=True, timeout=20).stdout.rstrip()
    except Exception as exc:  # noqa: BLE001 - diagnostic only
        return "(取得できませんでした: {})".format(exc)


def fmt_minutes(seconds):
    seconds = max(0, int(seconds))
    return "{}時間{:02d}分".format(seconds // 3600, seconds % 3600 // 60) \
        if seconds >= 3600 else "{}分{:02d}秒".format(seconds // 60, seconds % 60)


def main():
    if len(sys.argv) > 1:
        log = Path(sys.argv[1])
    else:
        logs = sorted(Path(".").glob("sweep*.log"), key=lambda p: p.stat().st_mtime)
        if not logs:
            sys.exit("ログが見つかりません。例: python3 benchmarks/gpu/check_progress.py sweep_thread.log")
        log = logs[-1]
    if not log.is_file():
        sys.exit("ログがありません: {}".format(log))

    lines = log.read_text(errors="replace").splitlines()
    text = "\n".join(lines)
    print("=== 経過状況: {}（最終更新 {}）===".format(
        log, datetime.datetime.fromtimestamp(log.stat().st_mtime).strftime("%H:%M:%S")))

    # ---- build phase (run_all_s73.sh)
    build_log = None
    m = re.search(r"\(log: (\S+build\.log)\)", text)
    if m:
        build_log = Path(m.group(1))
    if "build FAILED" in text:
        print("状態    : ビルド失敗。下の行を貼ってください。")
        print("\n".join(lines[-40:]))
        return 1
    if "make -f Makefile.gpu" in text and "build ok" not in text:
        print("状態    : ビルド中（GPU はまだ使いません）")
        if build_log and build_log.is_file():
            blines = build_log.read_text(errors="replace").splitlines()
            pct = [l for l in blines if re.search(r"\[\s*\d+%\]", l)]
            if pct:
                print("進み具合: " + pct[-1].strip()[:110])
            print("build.log 最終行: " + (blines[-1][:110] if blines else "(空)"))
        print_processes()
        return 0

    # ---- sweep phase
    planned = 0
    m = re.search(r"planned runs: (\{[^}]*\})", text)
    if m:
        try:
            planned = sum(ast.literal_eval(m.group(1)).values())
        except (ValueError, SyntaxError):
            planned = 0
    results = re.search(r"results: (\S+)", text)

    done, done_ref, durations = 0, 0, []
    problems, current, first, last = [], None, None, None
    for line in lines:
        s = STAMP_RE.match(line)
        if not s:
            continue
        stamp = datetime.datetime.strptime(s.group(1), "%Y-%m-%d %H:%M:%S")
        first = first or stamp
        last = stamp
        body = s.group(2)
        r = RUN_RE.match(body)
        if r:
            current = (stamp, r.group(1) + " " + r.group(2))
            continue
        d = DONE_RE.match(body)
        if d:
            if current and current[1].startswith("reference/"):
                done_ref += 1
            else:
                done += 1
                durations.append(float(d.group(1)))
            if re.search(r"FAIL|NOCONV|MISSING|NOREF", d.group(2)):
                problems.append("{} -> {}".format(current[1] if current else "?", d.group(2)))
            current = None

    finished = "summary:" in text and ("all runs ok" in text or "need attention" in text)
    if finished:
        state = "完了（すべて正常）" if "all runs ok" in text else "完了（要確認の run あり）"
    else:
        state = "実行中"
    print("状態    : " + state)
    if results:
        print("結果    : " + results.group(1))
    extra = "（ほかに VTU 比較用の CPU 基準 {} run）".format(done_ref) if done_ref else ""
    if planned:
        print("進み具合: {} / {} run 完了{}".format(done, planned, extra))
    else:
        print("進み具合: {} run 完了{}".format(done, extra))
    if first and last:
        print("経過時間: " + fmt_minutes((last - first).total_seconds()))
    if not finished and planned and durations and done < planned:
        remaining = (planned - done) * sum(durations) / len(durations)
        print("残り目安: 約" + fmt_minutes(remaining) + "（1 run の平均時間からの概算）")
    if current and not finished:
        print("実行中  : {}（{} から）".format(current[1], current[0].strftime("%H:%M:%S")))
    if problems:
        print("要確認  :")
        for p in problems:
            print("  " + p)
    else:
        print("要確認  : なし")
    if finished:
        m = re.search(r"summary: (\S+)", text)
        if m:
            print("summary : " + m.group(1))
    print("--- ログの最後の5行")
    print("\n".join(lines[-5:]))
    if not finished:
        print_processes()
    return 0


def print_processes():
    user = os.environ.get("USER", "")
    ps = sh(["ps", "-u", user, "-o", "pid,etime,args"]) if user else ""
    rows = [l for l in ps.splitlines()
            if re.search(r"run_sweep\.py|/main -i|make -f Makefile\.gpu|ncu ", l)
            and "check_progress" not in l]
    print("--- 動いているプロセス")
    print("\n".join(r[:150] for r in rows) if rows else "(見つかりません。終了しているか、別ユーザーです)")
    print("--- GPU（index, 使用率, メモリ）")
    print(sh(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
              "--format=csv,noheader"]))


if __name__ == "__main__":
    sys.exit(main())
