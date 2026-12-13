"""Build the three native helpers used by the archived LLaDA 2.0 profile."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sysconfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--optimized", action="store_true", help="also build the exact KV ledger scanner")
    args = parser.parse_args()
    runtime = args.checkout.resolve() / "bdlm_serving/runtime"
    build = args.build_dir.resolve()
    build.mkdir(parents=True, exist_ok=True)
    cxx = shlex.split(os.environ.get("CXX", "c++"))
    flags = ["-O3", "-std=c++17", "-fPIC", "-shared", "-fno-fast-math", "-ffp-contract=off"]
    include = "-I" + sysconfig.get_path("include")
    subprocess.run([*cxx, *flags, str(runtime / "mixedq_price_candidates.cc"),
                    "-o", str(build / "libmixedq_price.so")], check=True)
    subprocess.run([*cxx, *flags, include, str(runtime / "mixedq_quote_state.cc"),
                    "-o", str(build / "_mixedq_quote_state.so")], check=True)
    if args.optimized:
        source = Path(__file__).with_name("kv_ledger.c")
        module = runtime / ("_mixedq_gap_kv_ledger" + sysconfig.get_config_var("EXT_SUFFIX"))
        linker = shlex.split(sysconfig.get_config_var("LDSHARED"))
        subprocess.run([*linker, "-O3", "-fPIC", include, str(source), "-o", str(module)], check=True)


if __name__ == "__main__":
    main()
