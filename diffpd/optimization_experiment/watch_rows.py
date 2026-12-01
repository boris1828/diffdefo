#!/usr/bin/env python3
"""Live table of running chunk_stiffness_opt rows: one column per row (loss, rel err % of k_s k_b mu), one line per evaluation.
Iterations do not line up across rows (line searches differ), evaluations do; an evaluation a row spent inside a line search repeats
its last value, dimmed. Errors: green < 1 %, yellow < 10 %, red above.
usage: python3 watch_rows.py 26 27 28 29 30   (reads results/chunk_opt/row<N>.log next to this script, redraws every 5 s; Ctrl-C quits)"""
import os, re, shutil, sys, time

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "chunk_opt")
LINE = re.compile(r"it\s+(\d+) ev\s+(\d+)\s+L ([\d.e+-]+).*?rel err \(([^,]+), ([^,]+), ([^)]+)\)")
RESET, BOLD, DIM, CYAN = "\033[0m", "\033[1m", "\033[2m", "\033[36m"
GREEN, YELLOW, RED = "\033[32m", "\033[33m", "\033[31m"
CELL = 35          # visible width of one column: loss (8) + 2 + 3 errors (7 each, 1 apart) + 2
SEP = f" {DIM}│{RESET} "


def read(row):
    """{evaluation: (loss, [err %], carried)}, last evaluation, status."""
    vals, ev, status = {}, 0, "running"
    try:
        with open(os.path.join(LOG_DIR, f"row{row}.log")) as f:
            for line in f:
                m = LINE.search(line)
                if m:
                    ev = int(m[2])
                    vals[ev] = (float(m[3]), [100 * float(m[i]) for i in (4, 5, 6)], False)
                elif "RECOVERED" in line:
                    status = "recovered"
                elif "not recovered" in line or "ASSERT" in line:
                    status = "stopped"
    except FileNotFoundError:
        status = "no log"
    last = None
    for k in range(ev + 1):  # fill the evaluations a line search used with the last reported value
        if k in vals:
            last = vals[k]
        elif last:
            vals[k] = (last[0], last[1], True)
    return vals, ev, status


def err(e):
    color = GREEN if abs(e) < 1 else YELLOW if abs(e) < 10 else RED
    return f"{color}{e:+6.1f}%{RESET}"


def cell(v):
    if v is None:
        return " " * CELL
    loss, errs, carried = v
    text = f"{loss:.2e}  " + " ".join(err(e) for e in errs) + "  "
    return f"{DIM}{text}{RESET}" if carried else text


def main():
    rows = sys.argv[1:] or ["26", "27", "28", "29", "30"]
    while True:
        data = {r: read(r) for r in rows}
        n = max((d[1] for d in data.values()), default=0) + 1
        height = max(1, shutil.get_terminal_size().lines - 6)
        rule = f"{DIM}{'─' * 5}" + "─┼─".join("─" * CELL for _ in rows) + f"{RESET}"
        out = ["\033[H\033[J" + f"{BOLD}{'ev':<5}{RESET}" + SEP.join(f"{BOLD}{CYAN}{('row ' + r):<{CELL}}{RESET}" for r in rows),
               f"{'':<5}" + SEP.join(f"{DIM}{'loss':<10}{'k_s':>7} {'k_b':>7} {'mu':>7}  {RESET}" for _ in rows),
               rule]
        for k in range(max(0, n - height), n):
            out.append(f"{k:<5}" + SEP.join(cell(data[r][0].get(k)) for r in rows))
        out.append(rule)
        status = {"recovered": GREEN, "stopped": RED, "no log": RED}
        out.append(f"{'now':<5}" + SEP.join(f"{status.get(d[2], '')}{f'ev {d[1]}  {d[2]}':<{CELL}}{RESET}" for d in data.values()))
        print("\n".join(out), flush=True)
        time.sleep(5)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
