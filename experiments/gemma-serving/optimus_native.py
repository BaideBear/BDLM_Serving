"""Non-GPU preflight for the native Optimus batch engine with Gemma.

The n164 native environment is explicit:

* ``optimus-native-venv-7343a37-1204/bin/python`` (LMDeploy 0.11.1, Torch 2.8)
* ``optimus-t2t-ibs-7343a37-calibration-1204-v3`` (upstream.commit 7343a37)

This probe does not start CUDA.  It checks the native source/control hashes
against ``third_party/controls.json`` and asks the native Python to import
LMDeploy/Torch with ``CUDA_VISIBLE_DEVICES=""``.  A patched control or a
missing DiffusionGemma batch adapter is reported as a precise blocker, not as
"environment missing".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any


COMMIT = "7343a37b2a69337caa452f17b59727dc6665f039"
ENGINE_VERSION = "0.11.1"
CONTROL_SHA256 = {
    "sequence.py": "99c80047d517113579e04fd57443471a759a738dc30b206ba1342e0d4f9b3da2",
    "unmasking.py": "bbc3c3328e5497aa08aed6e04150ab0383f95dc06b4ff570a69adaed4a769746",
}


class NativeOptimusUnavailable(RuntimeError):
    """Native Optimus batch execution with Gemma is not accepted."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _engine_root(source: Path) -> Path | None:
    candidates = (
        source / "engine" / "lmdeploy",
        source / "third_party" / "Optimus" / "engine" / "lmdeploy",
    )
    return next((path for path in candidates if path.is_dir()), None)


def _source_commit(source: Path) -> str | None:
    marker = source / "upstream.commit"
    if marker.is_file():
        return marker.read_text().strip()
    try:
        result = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:
        return None
    if result.returncode == 0:
        return result.stdout.strip()
    return None


def probe_native_optimus(
    native_source: str | Path,
    *,
    native_python: str | Path | None = None,
    check_python: bool = True,
) -> dict[str, Any]:
    """Return a structured report; does not touch CUDA."""
    source = Path(native_source)
    engine = _engine_root(source)
    problems: list[str] = []
    report: dict[str, Any] = {
        "schema": "optimus-native-gemma-preflight-v1",
        "native_source": str(source),
        "native_python": str(native_python) if native_python else None,
        "engine": str(engine) if engine else None,
        "commit": _source_commit(source),
        "controls": {},
        "lmdeploy_version": None,
        "torch_version": None,
        "diffusiongemma_adapter": None,
        "problems": problems,
    }
    if engine is None:
        problems.append("native engine source not found")
        report["ok"] = False
        return report
    version_file = engine / "version.py"
    if not version_file.is_file():
        problems.append("missing engine/lmdeploy/version.py")
    elif f"__version__ = '{ENGINE_VERSION}'" not in version_file.read_text():
        problems.append(f"native engine is not LMDeploy {ENGINE_VERSION}")
    for name, expected in CONTROL_SHA256.items():
        path = engine / "pytorch" / "strategies" / "dllm" / name
        if not path.is_file():
            problems.append(f"missing {name}")
            report["controls"][name] = None
            continue
        actual = _sha(path)
        report["controls"][name] = actual
        if actual != expected:
            problems.append(
                f"{name} is patched ({actual}); frozen upstream is {expected}"
            )
    if report["commit"] != COMMIT:
        problems.append(
            f"upstream commit {report['commit']!r} != {COMMIT}"
        )
    adapters = (
        engine / "pytorch" / "models" / "diffusion_gemma.py",
        engine / "pytorch" / "models" / "diffusiongemma.py",
    )
    found = next((path for path in adapters if path.is_file()), None)
    report["diffusiongemma_adapter"] = str(found) if found else None
    if found is None:
        problems.append(
            "native Optimus engine has no DiffusionGemma batch adapter"
        )
    if check_python and native_python is not None:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONPATH"] = os.pathsep.join(
            [
                str(engine),
                str(source),
                env.get("PYTHONPATH", ""),
            ]
        ).strip(os.pathsep)
        try:
            result = subprocess.run(
                [
                    str(native_python),
                    "-c",
                    "import lmdeploy, torch; "
                    "print(lmdeploy.__version__, torch.__version__)",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
                env=env,
            )
        except Exception as exc:
            problems.append(f"native python probe failed: {type(exc).__name__}: {exc}")
        else:
            if result.returncode != 0:
                problems.append(
                    "native python cannot import lmdeploy/torch: "
                    + (result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "unknown")
                )
            else:
                fields = result.stdout.strip().split()
                if len(fields) >= 2:
                    report["lmdeploy_version"], report["torch_version"] = fields[:2]
                    if report["lmdeploy_version"] != ENGINE_VERSION:
                        problems.append(
                            f"native lmdeploy {report['lmdeploy_version']} != {ENGINE_VERSION}"
                        )
                else:
                    problems.append(f"unexpected native python output: {result.stdout!r}")
    report["ok"] = not problems
    return report


def require_native_optimus_batch(
    native_source: str | Path,
    *,
    native_python: str | Path | None = None,
    check_python: bool = True,
) -> dict[str, Any]:
    report = probe_native_optimus(
        native_source, native_python=native_python, check_python=check_python
    )
    if not report["ok"]:
        raise NativeOptimusUnavailable("; ".join(report["problems"]))
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-source", type=Path, required=True)
    parser.add_argument("--native-python", type=Path)
    parser.add_argument("--no-python-check", action="store_true")
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    report = probe_native_optimus(
        args.native_source,
        native_python=args.native_python,
        check_python=not args.no_python_check,
    )
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
