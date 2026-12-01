#!/usr/bin/env python3
"""Live table of running chunk_stiffness_opt rows: one column per row (loss, rel err % of k_s k_b mu), one line per accepted iteration.
Each column shows its own last iterations, bottom-aligned, prefixed by the evaluation count, so a fast row never hides a slow one.
Errors: green < 1 %, yellow < 10 %, red above.
usage: python3 watch_rows.py 26 27 28 29 30   (reads results/chunk_opt/row<N>.log next to this script, redraws every 5 s; Ctrl-C quits)"""
import os, re, shutil, sys, time

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "chunk_opt")
LINE = re.compile(r"it\s+(\d+) ev\s+(\d+)\s+L ([\d.e+-]+).*?rel err \(([^,]+), ([^,]+), ([^)]+)\)")
RESET, BOLD, DIM, CYAN = "\033[0m", "\033[1m", "\033[2m", "\033[36m"
GREEN, YELLOW, RED = "\033[32m", "\033[33m", "\033[31m"
CELL = 40          # visible width of one column: ev (4) + 1 + loss (8) + 2 + 3 errors (7 each, 1 apart) + 2
SEP = f" {DIM}│{RESET} "


def read(row):
    """[(ev, loss, [err %])] one per accepted iteration, last evaluation, status."""
    its, ev, status = [], 0, "running"
    path = os.path.join(LOG_DIR, f"row{row}.log")
    try:
        if time.time() - os.path.getmtime(path) > 600:  # killed runs write no end line; a live one logs every few minutes at most
            status = "idle"
        with open(path) as f:
            for line in f:
                m = LINE.search(line)
                if m:
                    ev = int(m[2])
                    its.append((ev, float(m[3]), [100 * float(m[i]) for i in (4, 5, 6)]))
                elif "RECOVERED" in line:
                    status = "recovered"
                elif "not recovered" in line or "ASSERT" in line:
                    status = "stopped"
    except FileNotFoundError:
        status = "no log"
    return its, ev, status


def err(e):
    color = GREEN if abs(e) < 1 else YELLOW if abs(e) < 10 else RED
    return f"{color}{e:+6.1f}%{RESET}"


def cell(v):
    if v is None:
        return " " * CELL
    ev, loss, errs = v
    return f"{DIM}{ev:>4}{RESET} {loss:.2e}  " + " ".join(err(e) for e in errs) + "  "


def main():
    rows = sys.argv[1:] or ["26", "27", "28", "29", "30"]
    while True:
        data = {r: read(r) for r in rows}
        height = max(1, shutil.get_terminal_size().lines - 6)
        cols = [[None] * max(0, height - len(d[0])) + d[0][-height:] for d in data.values()]  # bottom-aligned
        rule = f"{DIM}" + "─┼─".join("─" * CELL for _ in rows) + f"{RESET}"
        out = ["\033[H\033[J" + SEP.join(f"{BOLD}{CYAN}{('row ' + r):<{CELL}}{RESET}" for r in rows),
               SEP.join(f"{DIM}{'ev':>4} {'loss':<10}{'k_s':>7} {'k_b':>7} {'mu':>7}  {RESET}" for _ in rows),
               rule]
        for k in range(height):
            out.append(SEP.join(cell(c[k]) for c in cols))
        out.append(rule)
        status = {"recovered": GREEN, "stopped": RED, "no log": RED, "idle": YELLOW}
        out.append(SEP.join(f"{status.get(d[2], '')}{f'ev {d[1]}  {d[2]}':<{CELL}}{RESET}" for d in data.values()))
        print("\n".join(out), flush=True)
        time.sleep(5)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
