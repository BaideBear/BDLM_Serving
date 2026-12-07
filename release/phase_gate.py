"""Run measurement or offline grading under the same host-local process lock."""
import argparse
import fcntl
import os
from pathlib import Path


def acquire(path, phase):
    if phase not in ("measure", "score"):
        raise ValueError("unknown benchmark phase")
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        mode = fcntl.LOCK_SH if phase == "measure" else fcntl.LOCK_EX
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
    except BaseException:
        os.close(fd)
        raise
    return fd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("measure", "score"))
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    cmd = args.command
    if cmd[:1] == ["--"]:
        cmd = cmd[1:]
    if not cmd:
        p.error("missing foreground process")
    path = Path("/tmp") / f"bdlm-realbench-{os.getuid()}.lock"
    try:
        fd = acquire(path, args.phase)
    except BlockingIOError:
        p.exit(75, f"{args.phase} refused: conflicting benchmark phase active\n")
    os.set_inheritable(fd, True)
    if args.phase == "score":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
