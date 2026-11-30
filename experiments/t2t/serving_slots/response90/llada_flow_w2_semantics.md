# Canonical FlowBlock W2 width: padded window, not live width

Source evidence (stock `flowblock_packed.py`, third_party hash `7445d686…`):

* L215 `q_len = W * bl`; L281 gathers `q_tokens` over that full `q_len` and
  L293 forwards `inputs_embeds` of width `q_len` **every tick**, whether or not
  the second slot has spawned.
* `bdlm_serving/methods/flowblock/llada_active_w2.py` L122:
  `physical_width=(live if self.compact else 2)*B`. The archived
  `flow_w2` arm uses `compact=False` → **64 rows per tick**; only the separate
  `active_w2` compaction arm uses `live*B` (32/64).

Consequences:

* Stock W2 on task 0, cap 512: F=41, N=330, **Q=41×64=2624**.
* The earlier "Q=1888" was my arithmetic `Σ 32·open_counts`, not a hook or
  event measurement; it described the `active_w2` compaction arm, not stock W2.
* TPF = N/F is unaffected by Q (as stated); token efficiency N/Q is.
* Lorentz's mother (`q_tokens == physical_rows == 64` per tick) matches the
  canonical source; no counter adjustment is warranted.

Durable check still to run on a freed A2/A3: model-forward pre-hook recording the
actual `inputs_embeds.shape[1]` per call for stock W2 vs `active_w2`, plus the
token-id digest and phase, then the full W2 run in the same configuration.
