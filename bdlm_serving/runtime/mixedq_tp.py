"""Tensor parallelism for the in-process Mixed-Q runner.

The Mixed-Q controller is deterministic host code that reads full-vocabulary logits. Every
tensor parallel rank therefore runs the complete controller in its own process on one visible
GPU, the same way SGLang replicates its scheduler on each rank. Only the model forward is
sharded. Rank 0 publishes the result of record; the other ranks write beside it so their
ledgers can be compared with rank 0 once the run ends.

The launching guard sets ``MIXEDQ_TP_SIZE`` and ``MIXEDQ_TP_DEVICES`` (comma separated CUDA
UUIDs in rank order) in the environment of rank 0. Rank 0 starts ranks 1..N-1 as copies of
its own command line and gives each its own device.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from typing import Any, Callable

SIZE = "MIXEDQ_TP_SIZE"
RANK = "MIXEDQ_TP_RANK"
DEVICES = "MIXEDQ_TP_DEVICES"
VISIBLE = "MIXEDQ_TP_VISIBLE"
PORT = "MIXEDQ_TP_PORT"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _die_with_parent() -> None:
    """PR_SET_PDEATHSIG: a peer rank never outlives rank 0."""
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)


class TensorParallelGroup:
    def __init__(self, size: int, rank: int, devices: tuple[str, ...], port: int,
                 visible: tuple[str, ...] | None = None):
        if size < 2 or len(devices) != size or not 0 <= rank < size:
            raise ValueError(f"invalid tensor parallel group: size={size} rank={rank} devices={devices}")
        if len(set(devices)) != size:
            raise ValueError("tensor parallel ranks must use distinct GPUs")
        visible = tuple(visible) if visible else devices
        if len(visible) != size:
            raise ValueError("tensor parallel ranks need one CUDA_VISIBLE_DEVICES entry each")
        self.size, self.rank, self.devices, self.port = size, rank, devices, port
        # What each rank's CUDA_VISIBLE_DEVICES says: physical indices ("0", "4") when the
        # launcher knows them (SGLang's custom all-reduce parses them as integers), else UUIDs.
        self.visible = visible
        self._peers: list[tuple[int, subprocess.Popen, Any]] = []
        self.peer_dir: Path | None = None

    @property
    def is_primary(self) -> bool:
        return self.rank == 0

    @property
    def device(self) -> str:
        return self.devices[self.rank]

    @property
    def visible_device(self) -> str:
        return self.visible[self.rank]

    def output_dir(self, output: str | Path) -> Path:
        """Rank 0 keeps the requested directory; other ranks write next to it."""
        return peer_output_dir(output, self.rank)

    # Kept for callers that hold only the primary group and ask for an arbitrary rank.
    def dir_of(self, output: str | Path, rank: int) -> Path:
        return peer_output_dir(output, rank)

    def to_dict(self) -> dict[str, Any]:
        return {"size": self.size, "rank": self.rank, "devices": list(self.devices),
                "visible": list(self.visible), "port": self.port}

    def start_peers(self, peer_dir: str | Path) -> None:
        """Rank 0 starts the other ranks before any CUDA or torch.distributed initialisation."""
        self.peer_dir = Path(peer_dir)
        if not self.is_primary:
            return
        if self._peers:
            raise RuntimeError("tensor parallel peers were already started")
        if len(sys.orig_argv) < 2:
            raise RuntimeError("cannot re-execute the current command for tensor parallel ranks")
        self.peer_dir.mkdir(parents=True, exist_ok=False)
        for rank in range(1, self.size):
            env = dict(os.environ, MIXEDQ_TP_RANK=str(rank), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                       CUDA_VISIBLE_DEVICES=self.visible[rank], MIXEDQ_TP_PORT=str(self.port))
            env.pop("PYTHONSTARTUP", None)
            log = (self.peer_dir / f"rank{rank}.log").open("x")
            # The guard's lease descriptors stay valid in the peers so every rank can verify
            # the holder lease it inherited (SDAR_HOLDER_FDS).
            leases = tuple(int(value) for value in os.environ.get("SDAR_HOLDER_FDS", "").split(",")
                           if value.strip().isdigit() and int(value) > 2)
            try:
                process = subprocess.Popen([sys.executable, *sys.orig_argv[1:]], env=env,
                                           stdin=subprocess.DEVNULL, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=False,
                                           preexec_fn=_die_with_parent, pass_fds=leases)
            except BaseException:
                log.close()
                raise
            self._peers.append((rank, process, log))

    def stop_peers(self) -> None:
        for _, process, log in self._peers:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            log.close()

    def finish(self, output: str | Path,
               compare: Callable[[int, Path], dict[str, Any]] | None = None,
               *, timeout: float = 1800.0) -> dict[str, Any]:
        """Rank 0 waits for the peers and records whether their ledgers agree with its own."""
        if not self.is_primary:
            return self.to_dict()
        if not self._peers:
            raise RuntimeError("tensor parallel peers were never started")
        peers, failures = [], []
        for rank, process, log in self._peers:
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                code = -signal.SIGKILL
                process.wait()
            log.close()
            entry: dict[str, Any] = {"rank": rank, "device": self.devices[rank], "exit_code": code}
            if compare is not None and code == 0:
                entry["comparison"] = compare(rank, peer_output_dir(output, rank))
            peers.append(entry)
            if code != 0:
                failures.append(entry)
        result = self.to_dict()
        result["peers"] = peers
        result["ranks_agree"] = all(peer.get("comparison", {}).get("agree", False) for peer in peers)
        if failures:
            raise RuntimeError(f"tensor parallel peers failed: {failures}; logs in {self.peer_dir}")
        return result


def peer_output_dir(output: str | Path, rank: int) -> Path:
    """Where rank ``rank`` writes: the requested directory for rank 0, a sibling for others."""
    output = Path(output)
    if rank == 0:
        return output
    return output.with_name(output.name + f".tp-rank{rank}")


def from_env() -> TensorParallelGroup | None:
    """Return the group named by the environment, or None for an ordinary single-GPU run."""
    size = os.environ.get(SIZE)
    if not size or size == "1":
        if os.environ.get(RANK) not in (None, "", "0"):
            raise RuntimeError(f"{RANK} is set but {SIZE} is not")
        return None
    if not size.isascii() or not size.isdecimal() or int(size) < 2:
        raise ValueError(f"{SIZE} must be an integer of at least 2")
    size = int(size)
    devices = tuple(value.strip() for value in os.environ.get(DEVICES, "").split(",") if value.strip())
    rank_text = os.environ.get(RANK, "0")
    if rank_text not in tuple(str(value) for value in range(size)):
        raise ValueError(f"{RANK}={rank_text!r} is outside the group of {size}")
    visible = tuple(value.strip() for value in os.environ.get(VISIBLE, "").split(",") if value.strip())
    port_text = os.environ.get(PORT) or str(_free_port())
    if not port_text.isdecimal():
        raise ValueError(f"{PORT} must be a TCP port")
    group = TensorParallelGroup(size, int(rank_text), devices, int(port_text), visible or None)
    # Rank 0 names the rendezvous port once; later readers (the model runner, the peers)
    # must all see the same one.
    os.environ[PORT] = str(group.port)
    allowed = {group.visible_device, group.device}
    if group.is_primary:
        # The launcher starts rank 0 with the whole pair visible; it narrows to its own GPU
        # before the model runner initialises CUDA.
        allowed.add(",".join(group.visible))
        allowed.add(",".join(group.devices))
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in allowed:
        raise RuntimeError("a rank must start with exactly its own GPU visible")
    return group
