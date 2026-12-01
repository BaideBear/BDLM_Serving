# Ordered Q64 payment diagnostic: stage and receipts

Protocol `q64-ordered-payment-next-observation-v1`. H0 only. This is the
passive payment diagnostic in `gemma_ordinary_factor_registration.md`, not the
rejected tile proposal. The stage name starts with `gemma_q32_closing_h.`
solely because the unchanged guard validates that prefix; the GPU registration
enforces Q64.

## Source mapping

| Staged file | Exact origin |
|---|---|
| `gemma_ordinary_factor_audit_base.py` | Byte-for-byte copy of the checked-in `experiments/t2t/serving_slots/ordered_p/gemma_q32_closing_run.py` (SHA-256 `0f26e26146407f46eee225ebe0452f2917e7aa8291c87d3cdf53dd14124a55ee`). The alias allows the new runner to import the existing preflight and 30-layer physical observer. |
| `gemma_q32_closing_run.py` | Symlink to `gemma_ordinary_factor_run.py`. This is the entry name the unchanged guard invokes. |
| `gemma_q32_closing_h.sh` | Checked-in in the same directory; exact archived guard, SHA-256 `ed5de002da6352ecbbaad9d7bcfb8d294085690ae54efe0c936021b39704e76f`. |
| `gemma_q32_closing_archive.py`, `gemma_q32_closing_factor.py` | Exact files from the previous H0 `gemma_q32_closing_h.IkLHcgvf/source/`. These are byte copies of the historical close-grid `run.py`, `factor.py`; checked by both the prior source manifest and the original preflight. |
| `gemma_ordinary_factor.py`, `gemma_ordinary_factor_run.py`, `gemma_ordinary_factor_registration.md` | Exact scoped worktree files. |

The guard also checks the pinned physical implementation manifest
`runtime/gemma-q32-debt-rank-h0-six-v1/source.sha256`
(`4d25a379e827a5bb292f917a231326daf72508f806f5354afcdba752c264f806`)
and every listed file. The new run additionally pins `verified90-both.json`
from `results/gemma-live-q32q64-close-prefix-confirm84-v1`
(`0926efdde6945a8556494f5d1aaf9a841350a53ebc1cb88c1e235dc82f0f03b9`, A2
Q64 fused lane). The same-H0 causal parity control is the fresh unmodified
fused request, not a historical A2 run.

## Reproduce only with authorization for H0

From the worktree root, prepare a new n164 stage and copy the checked-in
guard and base runner along with the scoped sources:

```bash
src=experiments/t2t/serving_slots/ordered_p
stage=$(ssh -o BatchMode=yes -o ConnectTimeout=8 n164 '
  set -eu
  stage=$(mktemp -d /data1/project_data/gx-erqw-20261123/results/gemma_q32_closing_h.orderedpay64.XXXXXXXX)
  mkdir "$stage/source"
  printf "%s\n" "$stage"
')
scp -B -o ConnectTimeout=8 \
  "$src"/gemma_ordinary_factor{.py,_run.py,_receipt.py,_registration.md} \
  "$src"/gemma_q32_closing{_run.py,_h.sh} "n164:$stage/source/"
ssh -o BatchMode=yes -o ConnectTimeout=8 n164 bash -s -- "$stage" <<'REMOTE'
set -euo pipefail
umask 077
stage=$1
prior=/data1/project_data/gx-erqw-20261123/results/gemma_q32_closing_h.IkLHcgvf
(cd "$prior/source" && sha256sum --quiet --strict -c ../source.sha256)
cd "$stage/source"
cmp -s gemma_q32_closing_h.sh "$prior/source/gemma_q32_closing_h.sh"
cmp -s gemma_q32_closing_run.py "$prior/source/gemma_q32_closing_run.py"
mv gemma_q32_closing_run.py gemma_ordinary_factor_audit_base.py
ln -s gemma_ordinary_factor_run.py gemma_q32_closing_run.py
cp -p "$prior/source/"gemma_q32_closing_{archive,factor}.py .
cp -p "$prior/weights-verified.txt" ../weights-verified.txt
sha256sum gemma_* > ../source.sha256
read -r manifest _ < <(sha256sum ../source.sha256)
nohup bash gemma_q32_closing_h.sh "$stage" H0 run "$manifest" \
  </dev/null >../launcher.stdout 2>../launcher.stderr &
printf '%s\n' "$!" > ../launcher.pid
printf 'launcher=%s stage=%s manifest=%s\n' "$!" "$stage" "$manifest"
REMOTE
```

The guard runs CPU registration before holding the shared H0 lock and before
stopping the sole verified project holder. Its EXIT trap restores and verifies
the holder when the bounded worker leaves. Do not manually launch Python on
an already-held card or use H4/A800.

## Compact readout

For the observed run use
`stage=/data1/project_data/gx-erqw-20261123/results/gemma_q32_closing_h.orderedpay64.AgX5oNlc`.
Its source manifest is `3aa81bd1f7f1efcfa6270b64f6fa9c9c114124de5ca0fc3a6340af1e6aa1acd8`;
the H0 registration is `cd165cafc5344ae809f65cb16924988ee719093b5df0a0e0b1400737bc9a9594`.
To produce a safe-to-publish aggregate, run the reducer **on n164**:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=8 n164 \
  /data1/project_data/gx-erqw-20261123/runtime/venv/bin/python -B - "$stage" qualification \
  < "$src/gemma_ordinary_factor_receipt.py"
```

Use `final` instead of `qualification` only after both exit receipts and the
holder restoration receipt exist. Qualification is six exact anchor pairs,
not a frozen90 result. The reducer emits no prompts, IDs, logits, raw pair
tapes or answers, and `stdout.ndjson` stays on n164.

For a **future stage**, the current diagnostic entry point implements the
legacy guard's `verify-lane H0 <lane-directory>` command. This verifies the
worker receipt before the holder/launcher exit exists; it cannot declare the
handoff successful. Include the reducer in the staged source manifest. To
reproduce the exact historical stage, use the sources pinned in its manifest,
not the later adapter. The [original terminal outcome](gemma_ordinary_factor_h0_conclusion.md)
remains worker 0 / launcher 70. If the holder readiness timer expired, check
the live UUID and compute PID before using the project holder's longer
startup timeout; verify repeated heartbeat advances and the sole compute PID.
