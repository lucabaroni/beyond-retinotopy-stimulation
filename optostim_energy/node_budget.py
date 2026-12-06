"""Admit held reproduction jobs within the account-wide half-cluster budget."""
import argparse
import fcntl
import getpass
import os
from pathlib import Path
import subprocess
import time


def admit(state):
    nodes = subprocess.check_output(["sinfo", "-Nh", "-o", "%N"], text=True).split()
    limit = min(8, len(set(nodes)) // 2)
    rows = subprocess.check_output(
        ["squeue", "-u", getpass.getuser(), "-h", "-o", "%i|%T|%D|%R"], text=True
    )
    jobs = [line.split("|", 3) for line in rows.splitlines()]
    used = sum(
        int(n)
        for _, status, n, reason in jobs
        if status != "PENDING" or "held" not in reason.lower()
    )
    waiting = False
    for job, status, n, reason in jobs:
        if status != "PENDING" or "JobHeldUser" not in reason or not (state / job).is_file():
            continue
        if used + int(n) <= limit:
            subprocess.run(["scontrol", "release", job], check=True)
            used += int(n)
        else:
            waiting = True
    return waiting


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start"])
    parser.parse_args()
    state = Path(os.environ["STIM_BUDGET"])
    with (state / "dispatch.lock").open("a") as lock:
        while True:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                waiting = admit(state)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
            if not waiting:
                break
            time.sleep(15)
