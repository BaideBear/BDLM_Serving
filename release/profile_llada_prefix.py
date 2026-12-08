"""Stage a short on-device A/B in a private copy of the pinned edge-r2 tree."""
import hashlib
import sys
from pathlib import Path
from shutil import copyfile


def stage(root, manifest):
    root = Path(root)
    runtime = root / "bdlm_serving/runtime"
    assert root.name.startswith("llada-prefix-smoke-")
    driver = runtime / "mixedq_request_srt.py"
    assert hashlib.sha256(driver.read_bytes()).hexdigest() == "523bd107a4dc8bd361668e168f3ecaf2d7000ed1898238f15f3838dd0ee02738"
    def edit(path, old, new):
        text = path.read_text()
        assert text.count(old) == 1, old
        path.write_text(text.replace(old, new))
    source = Path(__file__).with_name("mixedq_sealed_slots.py")
    if not source.exists():
        source = Path(__file__).resolve().parents[1] / "bdlm_serving/runtime/mixedq_sealed_slots.py"
    copyfile(source, runtime / source.name)
    edit(driver, "def _slot_prefix(live):", '''def _slot_prefix(live):
    if environ.get("MIXEDQ_SEALED_SLOT_PREFIX") == "1":
        from .mixedq_sealed_slots import sealed_slot_prefix
        return sealed_slot_prefix(live)''')
    for path, fn, inside in [(driver, "_slot_prefix", "prefix"), (runtime / "mixedq_private_layout.py",
                                "compile_private_layout", "layout")]:
        edit(path, f"def {fn}(", f"from .diag_host_clock import timed_{inside}\n\n@timed_{inside}\ndef {fn}(")
    (runtime / "diag_host_clock.py").write_text('''from functools import wraps
from time import perf_counter_ns
totals = {}
def timer(key):
    def attach(fn):
        @wraps(fn)
        def wrapper(*a, **kw):
            start = perf_counter_ns()
            try:
                return fn(*a, **kw)
            finally:
                totals[key] = totals.get(key, 0) + perf_counter_ns() - start
        return wrapper
    return attach
timed_layout, timed_prefix = timer("layout"), timer("prefix")
''')
    bench = root / "tools/mixedq_scheduler32.py"
    edit(bench, "tasks = list(load_tasks(corpus, cohort).values())\n    Random(seed).shuffle(tasks)",
         '''tasks = [dict(index=i, prompt=t["prompt"]) for i,t in
             enumerate(json.loads(corpus.read_text())["samples"][:64])]''')
    edit(bench, "warm_count = max(256, 2*args.count)", "warm_count = 2*args.count")
    edit(bench, "finite_completed = set()", "finite_completed = set()\n    diag_ids = {}\n    from bdlm_serving.runtime.diag_host_clock import totals\n    totals.clear()")
    edit(bench, 'driver.report["requests"].pop(rid)\n                driver.report', '''diag_ids[rid] = driver.report["requests"].pop(rid)["output_ids"]
                driver.report''')
    edit(bench, 'status="complete", n_target=n, request_count=request_count,',
         'diag_host_ns=dict(totals), output_digest=fingerprint(sorted(diag_ids.items())), status="complete", n_target=n, request_count=request_count,')
    launch = root / "tools/mixedq_serving_speed_matrix.sh"
    edit(launch, '"${root%/*}/response-extension-20261201/samples.json"', f'"{manifest}"')


if __name__ == "__main__":
    stage(*sys.argv[1:])
