"""CPU contract checks for the vocabulary-parallel top-1 reduction."""

from types import SimpleNamespace
import unittest

import torch

from bdlm_serving.runtime.tp_logits import (
    _merge_sharded_statistics,
    _local_statistics,
    shard_token_segments,
)


class VocabularyShardTest(unittest.TestCase):
    def test_segments_exclude_padding_and_keep_global_ids(self):
        indices = SimpleNamespace(
            num_org_elements=3,
            num_org_elements_padded=4,
            org_vocab_start_index=10,
            num_added_elements=1,
            num_added_elements_padded=2,
            added_vocab_start_index=20,
            num_elements_padded=6,
        )
        lm_head = SimpleNamespace(
            shard_indices=indices,
            num_embeddings_per_partition=6,
        )
        self.assertEqual(
            shard_token_segments(lm_head),
            ((0, 3, 10), (4, 5, 20)),
        )

    def test_tp2_and_tp4_reduction_matches_full_vocab(self):
        torch.manual_seed(20261217)
        for world_size in (2, 4):
            vocab = 1003
            padded = 1024
            local = padded // world_size
            full = torch.randn(17, vocab, dtype=torch.bfloat16).float()
            full[0, 3] = 7.0
            full[0, local + 3] = 7.0
            full[1, -1] = 5.0
            full[1, local - 1] = 5.0
            shards, segments = [], []
            for rank in range(world_size):
                start = rank * local
                end = min((rank + 1) * local, vocab)
                valid = max(0, end - start)
                shard = torch.full((17, local), 1e6, dtype=torch.float32)
                if valid:
                    shard[:, :valid] = full[:, start:end]
                shards.append(shard)
                segments.append((0, valid, start) if valid else ())

            statistics = []
            for shard, shard_segments in zip(shards, segments):
                if shard_segments:
                    statistics.append(
                        _local_statistics(
                            shard,
                            (shard_segments,),
                            chunk_rows=5,
                        )
                    )
                else:
                    max_id = torch.iinfo(torch.int64).max
                    statistics.append(
                        (
                            torch.full((17,), float("-inf")),
                            torch.zeros(17),
                            torch.full((17,), max_id, dtype=torch.int64),
                            torch.tensor(True),
                        )
                    )
            global_max = torch.stack([item[0] for item in statistics]).amax(0)
            max_id = torch.iinfo(torch.int64).max
            global_id = torch.stack(
                [
                    torch.where(
                        item[0] == global_max,
                        item[2],
                        torch.full_like(item[2], max_id),
                    )
                    for item in statistics
                ]
            ).amin(0)
            global_sum = sum(
                item[1] * torch.exp(item[0] - global_max)
                for item in statistics
            )
            confidence = torch.reciprocal(global_sum)
            self.assertTrue(torch.equal(global_id, full.argmax(-1)))
            self.assertLess(
                float((confidence - full.softmax(-1).amax(-1)).abs().max()),
                1e-5,
            )

    def test_packed_shard_merge_matches_full_vocab(self):
        torch.manual_seed(20261217)
        for world_size in (2, 4):
            vocab = 1003
            padded = 1024
            local = padded // world_size
            full = torch.randn(17, vocab, dtype=torch.float32)
            full[0, 3] = full[0, local + 3] = 7.0
            full[1, -1] = full[1, local - 1] = 5.0
            packed = []
            for rank in range(world_size):
                start = rank * local
                end = min((rank + 1) * local, vocab)
                valid = max(0, end - start)
                shard = torch.full((17, local), 1e6, dtype=torch.float32)
                if valid:
                    shard[:, :valid] = full[:, start:end]
                    local_max, local_sum, local_id, finite = _local_statistics(
                        shard,
                        ((0, valid, start),),
                        chunk_rows=5,
                    )
                else:
                    local_max = torch.full((17,), float("-inf"))
                    local_sum = torch.zeros(17)
                    local_id = torch.full(
                        (17,), torch.iinfo(torch.int64).max, dtype=torch.int64
                    )
                    finite = torch.tensor(True)
                values = torch.stack(
                    (
                        local_max,
                        local_sum,
                        finite.float().expand(17),
                        torch.zeros(17),
                    ),
                    dim=1,
                )
                row = torch.cat(
                    (values.contiguous().view(torch.int64), local_id[:, None]),
                    dim=1,
                )
                packed.append(row)
            stats = torch.stack(packed)
            token_ids, confidence, finite = _merge_sharded_statistics(
                stats, torch.float32
            )
            self.assertTrue(bool(finite))
            self.assertTrue(torch.equal(token_ids, full.argmax(-1)))
            self.assertLess(
                float((confidence - full.softmax(-1).amax(-1)).abs().max()),
                1e-5,
            )


if __name__ == "__main__":
    unittest.main()
