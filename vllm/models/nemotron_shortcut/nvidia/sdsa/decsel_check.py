# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_SDSA_DECSEL_CHECK (debug, eager steps only): the fused decode
selector's rows against the dense decode selector's on the same inputs.

After the fused selection, the dense path (FlashInfer indexer_scores into the
decode-score buffer, then gvr_2's Top-K) runs on the same rows, and each row
is checked against the exactness bar for selection changes: the multiset of kept
scores bitwise equal (read from the dense FP32 scores), the same number of
kept keys, no duplicate or out-of-range key, and the same key set except on
tie rows (the K-th kept score equals an unkept key's). One log line per call:
SDSA_DECSEL_CHECK layer=... rows=... count_bad=... dup_or_range_bad=...
multiset_bad=... set_bad=... tie_rows=..."""

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


def compare_rows(
    scores: torch.Tensor, ends: torch.Tensor, ref: torch.Tensor, got: torch.Tensor
) -> dict:
    """Rows of `got` (fused) against `ref` (dense): key positions, -1 last;
    `scores` the dense FP32 scores, `ends` each row's key count."""
    n = ref.shape[0]
    res = dict(rows=n, count_bad=0, dup_or_range_bad=0, multiset_bad=0, set_bad=0, tie_rows=0)
    ninf = torch.tensor(float("-inf"), device=scores.device)
    for r0 in range(0, n, 64):
        r1 = min(n, r0 + 64)
        R, G = ref[r0:r1].long(), got[r0:r1].long()
        e = ends[r0:r1].long()
        rv, gv = R >= 0, G >= 0
        res["count_bad"] += int((rv.sum(1) != gv.sum(1)).sum())
        out_of_range = ((G >= e[:, None]) & gv).any(1)
        Gs = torch.where(gv, G, -1).sort(1).values
        dup = ((Gs[:, 1:] == Gs[:, :-1]) & (Gs[:, 1:] >= 0)).any(1)
        res["dup_or_range_bad"] += int((out_of_range | dup).sum())
        rows = torch.arange(r0, r1, device=scores.device)[:, None]
        rs = torch.where(rv, scores[rows, R.clamp(min=0)], ninf).view(torch.int32)
        gs = torch.where(gv, scores[rows, G.clamp(min=0)], ninf).view(torch.int32)
        multiset_bad = (rs.sort(1).values != gs.sort(1).values).any(1)
        res["multiset_bad"] += int(multiset_bad.sum())
        Rs = torch.where(rv, R, -1).sort(1).values
        set_bad = (Rs != Gs).any(1) & ~multiset_bad
        for i in set_bad.nonzero().flatten().tolist():
            row = r0 + i
            kept = scores[row, R[i][rv[i]]]
            kth = kept.min()
            res["set_bad"] += 1
            unkept_tied = int((scores[row, : int(e[i])] == kth).sum()) > int(
                (kept == kth).sum()
            )
            res["tie_rows"] += int(unkept_tied)
    return res


def check(layer: str, scores: torch.Tensor, ends: torch.Tensor, ref, got) -> None:
    res = compare_rows(scores, ends, ref, got)
    logger.warning(
        "SDSA_DECSEL_CHECK layer=%s %s",
        layer,
        " ".join(f"{k}={v}" for k, v in res.items()),
    )
