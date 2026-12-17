"""`LlamaSimpleMLP` pile-pretrained target, hosted on the shared transformer engine.

Torch reference (read-only, ground truth):
`param_decomp/experiments/lm/pretrain/models/llama_simple_mlp.py`, weights from
pretrain run `goodfire/spd/runs/t-9d2b8f02`. Llama-style pre-RMSNorm blocks under a
GPT2-style module tree `h.{i}.`: rotary GQA attention (`rotary_dim == head_dim`,
plain base-`rotary_base` rotate-half RoPE — NOT llama3-rescaled) and a GELU(tanh) MLP
`c_fc -> gelu -> down_proj`. `wte` and `lm_head` are tied; no biases anywhere.

The torch RoPE construction (`freq = base**(i/(rd/2))` tiled `.repeat(2)`,
`rotate_every_two` with `rotary_adjacent_pairs=False`) is exactly the rotate-half RoPE
of `param_decomp.target_ports.llama.rope_cos_sin`/`apply_rope` with `inv_freq = base**(-2i/hd)` —
pinned by the torch-fixture equivalence test (`param_decomp/tests/targets/simple_mlp_equivalence/`).

This module is the family DECLARATION: the site vocabulary (`SIMPLE_MLP_ANATOMY` binds
`q_proj`/…/`c_fc`/`down_proj` to the engine's structural roles, `PlainMLP` + `TiedHead`
select its anatomical arms), the torch config parser, and the checkpoint loaders. All
forwards run on `transformer.TransformerDecomposedModel`.

Decomposed sites are torch-module-path named: `h.{i}.attn.{q,k,v,o}_proj`,
`h.{i}.mlp.c_fc`, `h.{i}.mlp.down_proj`, each with its own C.

Weights load from the torch pretrain cache
(`<data_root>/pretrain_cache/<project>-<run_id>/`), converted once to
safetensors by `tools/convert_llama_simple_mlp_checkpoint.py` (torch venv).
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args, override

import equinox as eqx

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from jax.typing import DTypeLike
from jaxtyping import Array, Float
from safetensors import safe_open

from param_decomp.attention import AttentionImplementation
from param_decomp.core import family
from param_decomp.core.axes import Axes
from param_decomp.core.placement import PlacementRules
from param_decomp.core.pytree import ShardingTree
from param_decomp.sequence import SequenceLayout
from param_decomp.target_ports.llama import apply_rope, repeat_kv, rope_cos_sin
from param_decomp.core.components import SiteC, SiteDims, SiteSpec
from param_decomp.core.family import ArchFamily
from param_decomp.core.nonlinearity import NonlinearityAlignment
from param_decomp.targets.host import cpu_staging
from param_decomp.targets.lm_output import OutputEdge
from param_decomp.targets.transformer import (
    Anatomy,
    FrozenAttn,
    PlainMLP,
    PlainMLPKinds,
    TiedHead,
    TransformerDecomposedModel,
    TransformerLayer,
    anatomy_nonlinearity_alignment,
    anatomy_site_dims,
    build_engine_model,
)

# Plain-GELU MLP (LlamaSimpleMLP). The family's matrix vocabulary — the authored c-spec
# keys (lab-side) are typed by it, so a c-spec key and a target matrix cannot drift.
SimpleMlpMatrix = Literal["q_proj", "k_proj", "v_proj", "o_proj", "c_fc", "down_proj"]

KIND_ORDER: tuple[str, ...] = get_args(SimpleMlpMatrix)
"""Within-layer canonical site order = computation order, DERIVED from the `SimpleMlpMatrix`
vocabulary. The canonical site order (`site_specs`) is layer-ascending, then this."""
ATTN_KINDS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_KINDS = ("c_fc", "down_proj")
assert KIND_ORDER == ATTN_KINDS + MLP_KINDS, KIND_ORDER


SITE_NAME_PATTERN = re.compile(
    r"^h\.(\d+)\.(?:attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(c_fc|down_proj))$"
)


@dataclass(frozen=True)
class LlamaSimpleMLPConfig:
    vocab_size: int
    n_layer: int
    n_head: int
    n_kv_head: int
    n_embd: int
    n_intermediate: int
    rotary_base: float
    rms_norm_eps: float
    n_ctx: int
    tie_word_embeddings: bool = True
    attention_sinks: bool = False

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def n_rep(self) -> int:
        return self.n_head // self.n_kv_head


def config_from_model_config_dict(raw: dict[str, object]) -> LlamaSimpleMLPConfig:
    """Parse the pretrain run's `model_config.yaml` dict, refusing every torch-config
    variant this port does not implement (biases, adjacent-pair rotary, merged-qkv
    non-GQA attention). `flash_attention` is ignored: both torch paths compute the
    same causal SDPA math."""
    assert raw["model_type"] == "LlamaSimpleMLP", raw["model_type"]
    assert raw["use_grouped_query_attention"] is True, "merged-qkv (c_attn) unsupported"
    assert raw["attn_bias"] is False and raw["mlp_bias"] is False, "biases unsupported"
    assert raw["rotary_adjacent_pairs"] is False, "adjacent-pair rotary unsupported"
    tie_word_embeddings = raw.get("tie_word_embeddings", True)
    attention_sinks = raw.get("attention_sinks", False)
    assert isinstance(tie_word_embeddings, bool), tie_word_embeddings
    assert isinstance(attention_sinks, bool), attention_sinks
    cfg = LlamaSimpleMLPConfig(
        vocab_size=int(raw["vocab_size"]),  # pyright: ignore[reportArgumentType]
        n_layer=int(raw["n_layer"]),  # pyright: ignore[reportArgumentType]
        n_head=int(raw["n_head"]),  # pyright: ignore[reportArgumentType]
        n_kv_head=int(raw["n_key_value_heads"]),  # pyright: ignore[reportArgumentType]
        n_embd=int(raw["n_embd"]),  # pyright: ignore[reportArgumentType]
        n_intermediate=int(raw["n_intermediate"]),  # pyright: ignore[reportArgumentType]
        rotary_base=float(raw["rotary_base"]),  # pyright: ignore[reportArgumentType]
        rms_norm_eps=float(raw["rms_norm_eps"]),  # pyright: ignore[reportArgumentType]
        n_ctx=int(raw["n_ctx"]),  # pyright: ignore[reportArgumentType]
        tie_word_embeddings=tie_word_embeddings,
        attention_sinks=attention_sinks,
    )
    assert cfg.n_embd % cfg.n_head == 0 and cfg.n_head % cfg.n_kv_head == 0, cfg
    # the torch class forces rotary_dim = head_dim regardless of config; insist the
    # config agrees so nothing is silently overridden
    assert raw["rotary_dim"] == cfg.head_dim, (raw["rotary_dim"], cfg.head_dim)
    assert raw["block_size"] == cfg.n_ctx, (raw["block_size"], cfg.n_ctx)
    return cfg


def plain_rope_inv_freq(cfg: LlamaSimpleMLPConfig) -> Float[Array, " hd2"]:
    """`base**(-2i/head_dim)` fp32 — the torch `calculate_sin_cos_rotary` frequencies
    (`1 / base**(i/(rd/2))`), no llama3 rescaling."""
    exponents = jnp.arange(0, cfg.head_dim, 2, dtype=jnp.float32) / cfg.head_dim
    return 1.0 / (cfg.rotary_base**exponents)


def site_name(layer: int, kind: str) -> str:
    assert kind in KIND_ORDER, kind
    submodule = "attn" if kind in ATTN_KINDS else "mlp"
    return f"h.{layer}.{submodule}.{kind}"


def parse_site_name(name: str) -> tuple[int, str]:
    """`h.{i}.{attn,mlp}.{kind}` -> (layer, kind); rejects anything else (including
    kind/submodule mismatches like `attn.c_fc`)."""
    match = SITE_NAME_PATTERN.match(name)
    assert match is not None, (
        f"not a simple_mlp site: {name!r} (sites are h.{{i}}.attn.{{q|k|v|o}}_proj"
        f" / h.{{i}}.mlp.{{c_fc|down_proj}})"
    )
    layer, attn_kind, mlp_kind = match.groups()
    return int(layer), attn_kind if attn_kind is not None else mlp_kind


FAMILY = ArchFamily("simple_mlp", KIND_ORDER, site_name, parse_site_name)
"""This target's matrix grammar as data — the vocabulary + name renderer the tiled
`simple_mlp` c-specs resolve against."""

SIMPLE_MLP_KINDS = PlainMLPKinds(fc="c_fc", down="down_proj")

SIMPLE_MLP_ANATOMY = Anatomy(
    family=FAMILY,
    q="q_proj",
    k="k_proj",
    v="v_proj",
    o="o_proj",
    mlp=SIMPLE_MLP_KINDS,
)
"""This target's vocabulary bound to the shared engine's structural roles."""


def site_dims(cfg: LlamaSimpleMLPConfig, kind: str) -> SiteDims:
    """Dimensions of one per-layer matrix in right-mult orientation."""
    return anatomy_site_dims(SIMPLE_MLP_ANATOMY, cfg, kind)


def canonical_site_cs(site_cs: tuple[SiteC, ...]) -> tuple[SiteC, ...]:
    return family.canonical_site_cs(FAMILY, site_cs)


def nonlinearity_alignment(cfg: LlamaSimpleMLPConfig, kind: str) -> NonlinearityAlignment:
    return anatomy_nonlinearity_alignment(SIMPLE_MLP_ANATOMY, cfg, kind)


def site_specs(cfg: LlamaSimpleMLPConfig, site_cs: tuple[SiteC, ...]) -> tuple[SiteSpec, ...]:
    return family.site_specs(
        FAMILY,
        site_cs,
        lambda kind, c: site_dims(cfg, kind).dense(c),
        lambda kind: nonlinearity_alignment(cfg, kind),
        cfg.n_layer,
    )


# ----------------------------- weight loading -----------------------------


def load_model_config(cache_dir: Path) -> LlamaSimpleMLPConfig:
    return config_from_model_config_dict(
        yaml.safe_load((cache_dir / "model_config.yaml").read_text())
    )


def checkpoint_safetensors_path(cache_dir: Path) -> Path:
    candidates = sorted(cache_dir.glob("model_step_*.safetensors"))
    assert len(candidates) == 1, (
        f"expected exactly one model_step_*.safetensors under {cache_dir}, found "
        f"{candidates or 'none'} — convert the torch checkpoint once (torch venv; "
        f"converter at git tag `torch-oracle`): {cache_dir}"
    )
    return candidates[0]


WeightGetter = Callable[[str], Array]
"""Checkpoint key -> array, e.g. `h.0.attn.q_proj.weight`. `lm_head.weight` is NOT a
key — the head is tied to `wte.weight`."""


def _checkpoint_weight_getter(cache_dir: Path, dtype: DTypeLike) -> WeightGetter:
    handle = safe_open(str(checkpoint_safetensors_path(cache_dir)), framework="numpy")

    def get(key: str) -> Array:
        with cpu_staging():
            return jax.device_put(
                np.asarray(handle.get_tensor(key), dtype=dtype),
                jax.local_devices(backend="cpu")[0],
            )

    return get


class AttentionSinkFrozenAttn(FrozenAttn):
    """Plain GQA whose softmax has one learned zero-value sink slot per query head
    (GPT-OSS style; port of PR #1002's class onto the 7b1197d engine). Attention is
    computed explicitly in fp32 (no fused kernel supports the sink slot)."""

    sinks: Float[Array, " h"]

    def _sink_softmax(self, scores: Array, allowed: Array) -> Array:
        b, h, t, _ = scores.shape
        assert self.sinks.shape == (h,), (self.sinks.shape, h)
        scores = jnp.where(allowed[:, None, :, :], scores, -jnp.inf)
        sink = jnp.broadcast_to(self.sinks.astype(jnp.float32)[None, :, None, None], (b, h, t, 1))
        sharding = jax.typeof(scores).sharding
        if isinstance(sharding, NamedSharding) and not sharding.mesh.empty:
            sink = jax.sharding.reshard(sink, sharding)
        return jax.nn.softmax(jnp.concatenate((scores, sink), axis=-1), axis=-1)[..., :-1]

    def _rotated_qk(self, q_flat, k_flat, inv_freq, sequence):
        b, t, _ = q_flat.shape
        q = q_flat.reshape(b, t, self.n_head, self.head_dim)
        k = k_flat.reshape(b, t, self.n_kv_head, self.head_dim)
        q, k = self._prep_qk(q, k)
        q, k = q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3)
        cos, sin = rope_cos_sin(inv_freq, sequence.position_ids(), q_flat.dtype)
        return apply_rope(q, k, cos, sin)

    @override
    def core(self, q_flat, k_flat, v_flat, inv_freq, sequence: SequenceLayout, activation_row):
        b, t, _ = q_flat.shape
        assert q_flat.shape[-1] == self.n_head * self.head_dim, q_flat.shape
        q, k = self._rotated_qk(q_flat, k_flat, inv_freq, sequence)
        v = v_flat.reshape(b, t, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)
        k, v = repeat_kv(k, self.n_rep), repeat_kv(v, self.n_rep)
        scores = jnp.einsum("bhqd,bhkd->bhqk", q.astype(jnp.float32), k.astype(jnp.float32))
        scores = scores / self.head_dim**0.5
        allowed = sequence.attention_mask() & jnp.tril(jnp.ones((t, t), bool))
        probs = self._sink_softmax(scores, allowed)
        out = jnp.einsum("bhqk,bhkd->bhqd", probs.astype(v.dtype), v)
        out = out.transpose(0, 2, 1, 3).reshape(b, t, self.n_head * self.head_dim)
        return _transformer.constrain_activation(out, activation_row)

    @override
    def pattern(self, q_flat, k_flat, inv_freq, sequence: SequenceLayout):
        t = q_flat.shape[1]
        q, k = self._rotated_qk(q_flat, k_flat, inv_freq, sequence)
        k = repeat_kv(k, self.n_rep)
        scores = jnp.einsum("bhqd,bhkd->bhqk", q.astype(jnp.float32), k.astype(jnp.float32))
        scores = scores / self.head_dim**0.5
        allowed = sequence.attention_mask() & jnp.tril(jnp.ones((t, t), bool))
        return self._sink_softmax(scores, allowed)

    @override
    def shardings(self, placement: PlacementRules, axes: Axes) -> ShardingTree:
        placed = super().shardings(placement, axes)
        expected = (*self.wq.shape[:-2], self.n_head)
        assert self.sinks.shape == expected, (self.sinks.shape, expected)
        return eqx.tree_at(lambda a: a.sinks, placed, NamedSharding(placement.mesh, P()))


def _attn_from_weights(get, layer_idx, cfg, attention_implementation) -> FrozenAttn:
    kw = dict(
        wq=get(f"h.{layer_idx}.attn.q_proj.weight"),
        wk=get(f"h.{layer_idx}.attn.k_proj.weight"),
        wv=get(f"h.{layer_idx}.attn.v_proj.weight"),
        wo=get(f"h.{layer_idx}.attn.o_proj.weight"),
        n_head=cfg.n_head,
        n_kv_head=cfg.n_kv_head,
        head_dim=cfg.head_dim,
        n_rep=cfg.n_rep,
        implementation=attention_implementation,
    )
    if cfg.attention_sinks:
        return AttentionSinkFrozenAttn(sinks=get(f"h.{layer_idx}.attn.sinks"), **kw)
    return FrozenAttn(**kw)


def _layer_from_weights(
    get: WeightGetter,
    layer_idx: int,
    cfg: LlamaSimpleMLPConfig,
    attention_implementation: AttentionImplementation,
) -> TransformerLayer:
    return TransformerLayer(
        ln1=get(f"h.{layer_idx}.rms_1.weight"),
        ln2=get(f"h.{layer_idx}.rms_2.weight"),
        attn=_attn_from_weights(get, layer_idx, cfg, attention_implementation),
        mlp=PlainMLP(
            kinds=SIMPLE_MLP_KINDS,
            Wfc=get(f"h.{layer_idx}.mlp.c_fc.weight"),
            Wdown=get(f"h.{layer_idx}.mlp.down_proj.weight"),
        ),
    )


def build_decomposed_simple_mlp(
    embed: Array,
    layers: list[TransformerLayer],
    norm: Array,
    cfg: LlamaSimpleMLPConfig,
    sites: tuple[SiteSpec, ...],
    output_edge: OutputEdge,
    lm_head: Array | TiedHead | None = None,
) -> TransformerDecomposedModel:
    """`build_engine_model` at the SimpleMLP anatomy — plain-GELU MLP arm, TIED output
    head. `sites` must be canonical-ordered with dims matching `cfg`."""
    return build_engine_model(
        embed=embed,
        layers=layers,
        norm=norm,
        lm_head=TiedHead() if lm_head is None else lm_head,
        inv_freq=plain_rope_inv_freq(cfg),
        cfg=cfg,
        sites=sites,
        anatomy=SIMPLE_MLP_ANATOMY,
        output_edge=output_edge,
    )


def all_site_specs(cfg: LlamaSimpleMLPConfig) -> tuple[SiteSpec, ...]:
    """The full decomposable site set (every kind at every layer, C=1) — for a
    forward-only model (e.g. the torch-parity equivalence test) that decomposes nothing."""
    site_cs = tuple(
        SiteC(site_name(layer, kind), 1) for layer in range(cfg.n_layer) for kind in KIND_ORDER
    )
    return site_specs(cfg, canonical_site_cs(site_cs))


def target_from_weights(
    get: WeightGetter,
    cfg: LlamaSimpleMLPConfig,
    output_edge: OutputEdge,
    attention_implementation: AttentionImplementation,
) -> TransformerDecomposedModel:
    """Build a forward-only decomposed model from checkpoint-keyed weights, with the full
    decomposable site set. Used by the torch-parity equivalence test (it calls the no-capture
    clean forward, which is independent of the site config)."""
    return build_decomposed_simple_mlp(
        embed=get("wte.weight"),
        layers=[
            _layer_from_weights(get, i, cfg, attention_implementation) for i in range(cfg.n_layer)
        ],
        norm=get("ln_f.weight"),
        cfg=cfg,
        sites=all_site_specs(cfg),
        output_edge=output_edge,
        lm_head=_head(get, cfg),
    )


@cpu_staging()
def load_target_from_pretrain_cache(
    cache_dir: Path,
    cfg: LlamaSimpleMLPConfig,
    dtype: DTypeLike,
    output_edge: OutputEdge,
    attention_implementation: AttentionImplementation,
) -> TransformerDecomposedModel:
    """Forward-only decomposed model from the pretrain cache (full site set). For the
    torch-parity equivalence test; the real PD path uses
    `load_decomposed_lm_from_pretrain_cache`."""
    return load_decomposed_lm_from_pretrain_cache(
        cache_dir, cfg, all_site_specs(cfg), dtype, output_edge, attention_implementation
    )


@cpu_staging()
def load_decomposed_lm_from_pretrain_cache(
    cache_dir: Path,
    cfg: LlamaSimpleMLPConfig,
    sites: tuple[SiteSpec, ...],
    dtype: DTypeLike,
    output_edge: OutputEdge,
    attention_implementation: AttentionImplementation,
) -> TransformerDecomposedModel:
    """Load the `SimpleMLP` `DecomposedModel`: the full frozen model (tied embedding, all
    blocks, final norm) as fields plus the static decomposition `sites`."""
    get = _checkpoint_weight_getter(cache_dir, dtype)
    return build_decomposed_simple_mlp(
        embed=get("wte.weight"),
        layers=[
            _layer_from_weights(get, i, cfg, attention_implementation) for i in range(cfg.n_layer)
        ],
        norm=get("ln_f.weight"),
        cfg=cfg,
        sites=sites,
        output_edge=output_edge,
        lm_head=_head(get, cfg),
    )


def _head(get: WeightGetter, cfg: LlamaSimpleMLPConfig) -> Array | TiedHead:
    return TiedHead() if cfg.tie_word_embeddings else get("lm_head.weight")


import param_decomp.targets.transformer as _transformer  # noqa: E402  (constrain_activation)
