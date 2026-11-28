# Gemma Q512 two-block Live: independent physical-row gate

Offline audit of the completed Q512 candidate on n164. No model was loaded,
no GPU was used, and no generation was run. The raw tapes remain on n164.

## Fixed evidence

| Item | Value |
|---|---|
| Commit | `6175e24b37d81d55361b0565ef107ad1e04f3cb6` |
| Profile | `dense_stop_joint_verified_eos` |
| Offer / cap / dtype | 512 / 2048 / bf16 |
| Source manifest | `ee789b4d0664047eaf937752c506e8d0dfdc132391494a75c01dc90db0e925cd` |
| Executor | `5681908c23b5549b8fbf26b75aea0bb3fc15947337bd672aff8e0b149adc8530` |
| Checkpoint manifest | `ceb951734eb354728d7ba984093739119addbeda981b554af46d5dc105071f53` |
| Samples | `bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed` |
| Scorer | `a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692` |
| Physical GPU | `GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5` (A2) |
| Transport | `pipeline.exit = 0 0`; `worker.stderr` ends `A2_RELEASE rc=0` |
| Completion | `formal_complete`, 90 cases, qualified |

Strict/candidate panel raw tapes are byte-identical:

| Index | Strict SHA-256 | Full SHA-256 |
|---:|---|---|
| 0 | `c0a75df1fe4b984f8e5f7377f3cb662b815596fff12a1735bafc7f408267a0d0` | same |
| 2 | `a4b43b266764920f155a5c48a1c5270bb1767a57f89fe13e3e1230bc4f3a492f` | same |

## Result

The reconstructed physical rows match the registered progress receipts on all
90 cases, including `N/F/Q`, decoder/encoder bills, peak, terminal, output
digest and correctness. The aggregate reproduces the published Q512 Live point:
**84/90, TPF 25.5956, TE 7.417%**.

| Cohort | Correct | N | F | Q | Macro TPF | TE | Peak | Terminals |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Original 30 | 28/30 | 9,930 | 436 | 134,831 | 24.9228 | 7.3648% | 512 | 30 eos |
| New 60 | 56/60 | 21,660 | 907 | 291,081 | 25.9320 | 7.4412% | 512 | 60 eos |
| Frozen 90 | 84/90 | 31,590 | 1,343 | 425,912 | 25.5956 | 7.4170% | 512 | 90 eos |

Full counts:

```text
decoder_F=1266  encoder_F=77  encoder_Q=19712  prefill_Q=10065
over=0  build_Q=0  extra_full_admission_F=0
later_first_full_F=82  later_first_full_Q=20992  rolling_Q=425912
```

## Q512 contract actually checked

- **Two-block active geometry:** every event is one of
  `dense_single`, `dense_joint`, `dense_head_debt`, `rebuild_sample`,
  `verify_joint_paid`, `verify_paid`, `verify` or `rebuild`; each part is a
  256-row canvas; the union of parts equals the paid positions.
- **1/2 gate:** the first tail spawn requires a fully initialized head and
  `head_mask_before <= 128`.
- **85 real projections:** exactly 30 `q_proj`, 30 `k_proj` and 25 `v_proj`
  streams, each with the event's actual width. Shared-KV layers omit `v_proj`.
- **Head verification and tail sampling:** `dense_joint` samples both live
  canvases; `dense_head_debt` samples the head and drains the tail;
  `verify_joint_paid` verifies the head and drains the tail. A discarded tail
  is allowed only on head EOS, with no encoder and no remaining tail debt.
- **Encoder commit / paid argmax:** each committed block is exactly the
  verified argmax of the completed head; the encoder position range is the
  head's 256 rows; no encoder runs on an EOS-bearing head.
- **Terminal:** output is committed blocks plus the verified prefix through
  EOS; all 90 cases end at EOS.
- **Billing:** every decoder/encoder forward is counted from the raw work
  ledger; `F = decoder_F + encoder_F`, `Q = sum(decoder widths)`,
  `encoder_Q = 256 * encoder_F`, `prefill_Q = prompt length`.

`full_admission = 0` on this cohort. All Q512 routes are dense/rebuild
routes, never `sparse`; the later-canvas admission hook is therefore not
exercised here. This is reported, not inferred as a success.

Five tails are discarded after head EOS:

| Index | Tick | Discarded ordinal |
|---:|---:|---:|
| 12 | 8 | 1 |
| 38 | 9 | 1 |
| 50 | 19 | 2 |
| 67 | 25 | 3 |
| 74 | 6 | 1 |

## Independent native input and rescore

For every case, `gemma-native-argmax-h0-v4/pairs/<index>.json` supplies
`input_sha`. The audit reconstructs the exact processor tensors with
`AutoProcessor.apply_chat_template`, checks the full-tensor digest (including
`input_ids`, `attention_mask` and `mm_token_type_ids`), then compares the
actual prompt IDs to the Q512 prefill. All 90 match.

Native evidence:

```text
complete.json       146a0c7b2ceb5b998786c99e9f5ad32168234da6c0258c3657eefe8e8659f72c
registration.json   9abf5dec592f978b4b8c9ad82ab19d9d4956c61d8e5f5ac6e259bb6714538d0e
qualified-six.json  e85836e5e4099fed151e65ba1450aacc9c81a76b8f5edb6d32f6539a0f340afe
receipts.ndjson     b95a7a3aec58ac20e2abe98b7ef5f4932e0a643674c6ac9469bc26096a1bdb02
input_digest src    68747ff8c4d7c46ebc2df48dd2b99f2acca13c752ef1ee4c7db166fc600ec2a7
processor_config    32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c
pair-file digest    8befd6542cbf1e472b7290898ed0354bc94e02b2d2507a54c48bc8d799263248
```

Official CPU rescore used `bdlm_serving/evaluation/scoring.py` at the pinned
hash and `math-verify 0.8.0`; all 90 rescored results match the recorded
scores. The tokenizer template also reproduces the observed prompt IDs.

## Source hashes

| File | SHA-256 |
|---|---|
| `experiments/t2t/serving_slots/gemma_full_admission.py` | `5681908c23b5549b8fbf26b75aea0bb3fc15947337bd672aff8e0b149adc8530` |
| `experiments/t2t/serving_slots/gemma_verified_eos.py` | `9e014408cd7d638107ba045ab72cb2cd7c6c0bf6c49a5430445fec324be3b048` |
| `experiments/t2t/serving_slots/gemma_fixed_dual.py` | `94137d48feb4aec61a07cb19d9f91d1f559dd569d49a9360c867360622c7f23d` |
| `bdlm_serving/evaluation/scoring.py` | `a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692` |
| `bdlm_serving/evaluation/frozen90.py` | `61b6875c18ee761ce36149a5c391a70ebdaf29cd3b7da77d670ea4f015c46704` |
| `source.sha256` | `ee789b4d0664047eaf937752c506e8d0dfdc132391494a75c01dc90db0e925cd` |
| `panel512.py` | `9b9f902a2d2426e84b2ba70b2e033f1a2cd6547781b71b8de39ac388c0841f39` |
| `tape_a800.py` | `86ef0ed5ba03e1c2d79220c3997578ccd3311093aadca9ea15db23755217feaf` |

Run-file hashes:

```text
complete.json      2349bfaffd661476f94a8c3c03b449291f601a7bcc1240d98028ca7b06d1b397
qualification.json 219b14e3abf4993d0a00c344a842e1bf9e7ad659b7f656aa46b2b197f3054467
progress.ndjson    49d87861d3f88000a95ad70bc12ce77d3fae81f1686600e4a7b8919bd1a38369
pipeline.exit      0ccdb5a77ba5bf7687f2565a8ed97dfb9c1af45503c496fb646312239fab5101
worker.stderr      d51ac593e377a64c3ceb48d1ec6776c5a140b7672e3a0fe8720651479e49b369
```

Audit implementation:

```text
tools/gemma_joint_physical_rows.py      f1c9efdc831da6eebc1100902c71cdc251cc57787fdf12709084d3ba10c596cd
tools/gemma_fixed_physical_rows.py      2ef5281ebfaf7451cb0e2ec08ebde8be5cda9b809f76ff6ecad08e1afd9e60de
tools/fixed_admission_rows.py           bdf6cc09b8339018563729f81b5568aed9ad82622b2cc42c1083b0033052dd7a
```

## Files

- `gemma-q512-joint-frozen90.json` — full fixed90_gate document, including
  per-case rows, seal digests, native evidence and source hashes.
  SHA-256: `29f14a0f78335f882ebd2dedb295bf29003ed0dfab8f410b34156e6dd2eaebb3`.
- `cases.csv` — one compact row per case (90 rows plus header).
  SHA-256: `19de7affdc0049dad03b2ab4c13a2f8c3f85ba5149a7aeea96460822461be176`.

The document passes `fixed90_gate.audited` with the custom key
`("gemma", 512) -> (executor, source manifest, checkpoint, scorer)`.

## Reproduce

On n164, from a source checkout at the pinned commit, with CPU-only Python
and the Q512 run/native roots:

```bash
CUDA_VISIBLE_DEVICES= \
PYTHONPATH="$SRC:$DEPS:$FIXED_DEPS" \
python -B tools/gemma_joint_physical_rows.py \
  --root /data1/project_data/gx-erqw-20261123/results/gemma-q512-admission-a2-6175e24-v2 \
  --samples /data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/prefix90/samples.json \
  --checkpoint /data1/project_data/gx-erqw-20261123/models/diffusiongemma-cd40195 \
  --native-root /data1/project_data/gx-erqw-20261123/results/gemma-native-argmax-h0-v4 \
  --out /tmp/q512-audit/out
```

`DEPS` is the transformers 5.12.0 dependency directory and `FIXED_DEPS` is
the math-verify 0.8.0 dependency directory. No model weights are loaded.

## Limits

This is hook/event consistency plus official rescoring. It does not replay
logits, sampler RNG, KV contents or a parent counterfactual. The Q512
`full_admission` branch is implemented in the auditor but had zero exposures
on this cohort, so this document does not claim an admission benefit.
