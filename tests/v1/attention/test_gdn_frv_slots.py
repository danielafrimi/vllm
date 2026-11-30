# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_NM4_GDP_FRV_SLOTS=2 (FRV's capacity stage).

Under FRV the GDP verify reads and writes spec columns 0 (snapshot) and 1
(draft records) only, so each request reserves 1 draft-state block per Mamba
group. The block table then carries 1 + 1 state columns, and the GDN builder's
spec-decode state indices (persistent FULL-graph buffer, build(),
update_block_table(), capture) must be that wide: at today's num_spec + 1 the
FULL-graph copy fails (negative control below). Off, every shape is as before.
"""

import pytest
import torch

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import SpeculativeConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba import abstract
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor
from vllm.v1.kv_cache_interface import MambaSpec

BLOCK_SIZE = 16
DEVICE = torch.device("cpu")
NUM_SPEC = 5
FLAGS = ("VLLM_NM4_GDP_FRV_SLOTS", "VLLM_NM4_GDP_FRV", "VLLM_NM4_GDP_RECUR")
ON = {"VLLM_NM4_GDP_FRV_SLOTS": "2", "VLLM_NM4_GDP_FRV": "1", "VLLM_NM4_GDP_RECUR": "cuda"}
# Spec decodes (full MTP-5 windows) across block boundaries, then a padded row.
SEQ_LENS = [50, 37, 90, 6]
QUERY_LENS = [6, 6, 6, 0]
DRAFTS = [5, 5, 5, -1]


def _env(monkeypatch, on: bool, **extra: str | None) -> None:
    for name in FLAGS:
        monkeypatch.delenv(name, raising=False)
    for name, value in {**(ON if on else {}), **extra}.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


def _config(num_spec=NUM_SPEC, full_cuda_graph=False, prefix_caching=False):
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B", block_size=BLOCK_SIZE
    )
    vllm_config.compilation_config.cudagraph_mode = (
        CUDAGraphMode.FULL_AND_PIECEWISE if full_cuda_graph else CUDAGraphMode.NONE
    )
    if num_spec:
        vllm_config.speculative_config = SpeculativeConfig(
            method="ngram", num_speculative_tokens=num_spec
        )
    vllm_config.cache_config.enable_prefix_caching = prefix_caching
    return vllm_config


def _builder(vllm_config) -> GDNAttentionMetadataBuilder:
    spec = MambaSpec(block_size=BLOCK_SIZE, shapes=((16, 64),), dtypes=(torch.float16,))
    return GDNAttentionMetadataBuilder(
        kv_cache_spec=spec,
        layer_names=["layer.0"],
        vllm_config=vllm_config,
        device=DEVICE,
    )


def _common(builder, seq_lens=SEQ_LENS, query_lens=QUERY_LENS):
    """Common metadata whose block table also holds each request's draft-state
    blocks, as the runner's does (1 + num_speculative_blocks state columns)."""
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=query_lens), BLOCK_SIZE, DEVICE
    )
    table = common.block_table_tensor
    n, k = table.shape[0], builder.num_speculative_blocks
    extra = table.max() + 1 + torch.arange(n * k, dtype=table.dtype).view(n, k)
    return common.replace(block_table_tensor=torch.cat([table, extra], dim=1))


def _expected_rows(builder, common, prefix_caching: bool) -> torch.Tensor:
    """The state columns the runner hands the GDN layers: the block table's
    first 1 + K columns, or with prefix caching the running block and the K
    after it (mamba_get_block_table_tensor)."""
    k = builder.num_speculative_blocks
    table = common.block_table_tensor
    if prefix_caching:
        table = mamba_get_block_table_tensor(
            table, common.seq_lens, builder.kv_cache_spec, True, k
        )
    return table[:, : 1 + k]


def _build(builder, common):
    return builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=torch.ones(len(DRAFTS), dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.tensor(DRAFTS, dtype=torch.int32),
    )


@pytest.mark.parametrize(
    "value, expected", [("", False), ("0", False), ("off", False), ("2", True)]
)
def test_flag_values(monkeypatch, value, expected):
    monkeypatch.setenv("VLLM_NM4_GDP_FRV_SLOTS", value)
    assert abstract.gdp_frv_slots_enabled() is expected


@pytest.mark.parametrize("value", ["1", "3", "6", "on"])
def test_flag_rejects_other_values(monkeypatch, value):
    monkeypatch.setenv("VLLM_NM4_GDP_FRV_SLOTS", value)
    with pytest.raises(ValueError, match="only 2"):
        abstract.gdp_frv_slots_enabled()


def test_num_speculative_blocks(monkeypatch):
    vllm_config = _config()
    _env(monkeypatch, on=False)
    assert abstract.get_mamba_num_speculative_blocks(vllm_config) == NUM_SPEC
    _env(monkeypatch, on=True)
    assert abstract.get_mamba_num_speculative_blocks(vllm_config) == 1
    _env(monkeypatch, on=True, VLLM_NM4_GDP_RECUR="cuda:64")
    assert abstract.get_mamba_num_speculative_blocks(vllm_config) == 1
    # ReplaySSM off-path unchanged with the flag off.
    _env(monkeypatch, on=False)
    vllm_config.cache_config.use_replayssm = True
    assert abstract.get_mamba_num_speculative_blocks(vllm_config) == 0


@pytest.mark.parametrize(
    "extra",
    [
        {"VLLM_NM4_GDP_FRV": None},
        {"VLLM_NM4_GDP_FRV": "0"},
        {"VLLM_NM4_GDP_RECUR": None},
        {"VLLM_NM4_GDP_RECUR": "triton"},
    ],
)
def test_refused_without_frv(monkeypatch, extra):
    _env(monkeypatch, on=True, **extra)
    with pytest.raises(ValueError, match="VLLM_NM4_GDP_FRV_SLOTS=2"):
        abstract.get_mamba_num_speculative_blocks(_config())


def test_refused_without_drafts_or_with_replayssm(monkeypatch):
    _env(monkeypatch, on=True)
    with pytest.raises(ValueError, match="speculative"):
        abstract.get_mamba_num_speculative_blocks(_config(num_spec=0))
    vllm_config = _config()
    vllm_config.cache_config.use_replayssm = True
    with pytest.raises(ValueError, match="ReplaySSM"):
        abstract.get_mamba_num_speculative_blocks(vllm_config)


class _OtherMamba(MambaBase):
    def get_state_shape(self):
        return ((1, 1),)

    def get_state_dtype(self):
        return (torch.float32,)

    @property
    def mamba_type(self):
        return MambaAttentionBackendEnum.GDN_ATTN


class NemotronShortcutGDPMixer(_OtherMamba):
    """Stands in for the GDP mixer (checked by class name)."""


def test_refused_with_other_mamba_layers(monkeypatch):
    _env(monkeypatch, on=True)
    vllm_config = _config()
    ctx = vllm_config.compilation_config.static_forward_context
    ctx["gdp.0"] = NemotronShortcutGDPMixer()
    assert abstract.get_mamba_num_speculative_blocks(vllm_config) == 1
    ctx["other.0"] = _OtherMamba()
    with pytest.raises(ValueError, match="_OtherMamba"):
        abstract.get_mamba_num_speculative_blocks(vllm_config)


@pytest.mark.parametrize("aligned_precompute", [False, True])
@pytest.mark.parametrize("prefix_caching", [False, True])
@pytest.mark.parametrize("full_cuda_graph", [False, True])
@pytest.mark.parametrize("on", [False, True], ids=["off", "frv2"])
def test_spec_state_indices_width(
    monkeypatch, on, full_cuda_graph, prefix_caching, aligned_precompute
):
    if aligned_precompute and not prefix_caching:
        pytest.skip("MRV2 precomputes aligned indices with prefix caching only")
    _env(monkeypatch, on=on)
    builder = _builder(_config(NUM_SPEC, full_cuda_graph, prefix_caching))
    k = 1 if on else NUM_SPEC
    assert builder.num_speculative_blocks == k
    assert builder.spec_state_width == 1 + k
    assert builder.spec_state_indices_tensor.shape[1] == 1 + k
    common = _common(builder)
    want = _expected_rows(builder, common, prefix_caching)
    if aligned_precompute:
        builder.mamba_aligned_state_indices = want.clone()
    meta = _build(builder, common)
    assert meta.num_spec_decodes == 3 and meta.num_prefills == 0
    got = meta.spec_state_indices_tensor
    assert got is not None
    if full_cuda_graph:
        # Padded rows keep the buffer's batch size and read the null block.
        assert got.data_ptr() == builder.spec_state_indices_tensor.data_ptr()
        assert got.shape == (len(DRAFTS), 1 + k)
        assert bool((got[3:] == 0).all())
    else:
        assert got.shape == (3, 1 + k)
    torch.testing.assert_close(got[:3], want[:3].to(got.dtype))


@pytest.mark.parametrize("full_cuda_graph", [False, True])
@pytest.mark.parametrize("on", [False, True], ids=["off", "frv2"])
def test_update_block_table_matches_build(monkeypatch, on, full_cuda_graph):
    """Another Mamba group's metadata re-gathered from this group's aligned
    indices equals its own build() (prefix caching, MRV2)."""
    _env(monkeypatch, on=on)
    src, dst, ref = (_builder(_config(NUM_SPEC, full_cuda_graph, True)) for _ in range(3))
    common = _common(ref)
    aligned = _expected_rows(ref, common, True)
    dst.mamba_aligned_state_indices = ref.mamba_aligned_state_indices = aligned
    expected = _build(ref, common)
    source = _build(src, _common(src))
    meta = dst.update_block_table(source, common.block_table_tensor, common.slot_mapping)
    torch.testing.assert_close(
        meta.spec_state_indices_tensor, expected.spec_state_indices_tensor
    )
    assert meta.spec_state_indices_tensor.shape[1] == (2 if on else NUM_SPEC + 1)


@pytest.mark.parametrize("on", [False, True], ids=["off", "frv2"])
def test_cudagraph_capture_build(monkeypatch, on):
    """build_for_cudagraph_capture (decode-only FULL capture, rows of 1 + num_spec
    tokens) takes the same width."""
    _env(monkeypatch, on=on)
    builder = _builder(_config(NUM_SPEC, True, True))
    lens = [NUM_SPEC + 1] * 4
    common = _common(builder, seq_lens=lens, query_lens=lens)
    builder.mamba_aligned_state_indices = _expected_rows(builder, common, True)
    meta = builder.build_for_cudagraph_capture(common)
    assert meta.spec_state_indices_tensor.shape == (4, 2 if on else NUM_SPEC + 1)


def test_old_width_fails_with_two_slots(monkeypatch):
    """Negative control: with 2 state columns in the block table, today's
    (num_spec + 1)-wide FULL-graph buffer cannot take the rows (the crash
    expected at gdn_attn.py's copy)."""
    _env(monkeypatch, on=True)
    builder = _builder(_config(NUM_SPEC, True, True))
    common = _common(builder)
    builder.mamba_aligned_state_indices = _expected_rows(builder, common, True)
    builder.spec_state_width = NUM_SPEC + 1
    builder.spec_state_indices_tensor = torch.empty(
        (builder.decode_cudagraph_max_bs, NUM_SPEC + 1), dtype=torch.int32
    )
    with pytest.raises(RuntimeError):
        _build(builder, common)
