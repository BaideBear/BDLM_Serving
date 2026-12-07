"""Run measurement or offline grading under the same host-local process lock."""
import argparse
from contextlib import contextmanager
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


def lock_path():
    return Path("/tmp") / f"bdlm-realbench-{os.getuid()}.lock"


@contextmanager
def offline_scoring():
    """Also guard standalone scorer invocations, before reading any answers."""
    path = lock_path()
    inherited = os.environ.get("BDLM_EXCLUSIVE_SCORE_FD")
    held = False
    if inherited and inherited.isdecimal():
        try:
            held = os.path.samestat(os.fstat(int(inherited)), path.stat())
        except OSError:
            pass
    fd = None if held else acquire(path, "score")
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        yield
    finally:
        if fd is not None:
            os.close(fd)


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
    path = lock_path()
    try:
        fd = acquire(path, args.phase)
    except BlockingIOError:
        p.exit(75, f"{args.phase} refused: conflicting benchmark phase active\n")
    os.set_inheritable(fd, True)
    os.environ.pop("BDLM_EXCLUSIVE_SCORE_FD", None)
    if args.phase == "score":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["BDLM_EXCLUSIVE_SCORE_FD"] = str(fd)
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
