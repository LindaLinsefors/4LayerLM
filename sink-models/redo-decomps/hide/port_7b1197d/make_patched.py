"""Build llama_simple_mlp.py for param-decomp commit 7b1197d WITH attention sinks + an
untied head -- a port of PR #1002's target edits (commit 82a67f71c) onto the newer engine.

Input:  llama_simple_mlp_orig.py  (`git show 7b1197d09:param_decomp/targets/llama_simple_mlp.py`)
Output: llama_simple_mlp.py       (copied over the installed module in the Modal image)

Every edit is an exact, asserted string replacement, so a mismatch fails loudly.
The sink math is PR #1002's GPT-OSS equation: append each head's learned scalar to the
real-key logits, softmax over keys + sink, drop the sink probability, mix values.
Default config values (tied head, no sinks) leave the original behavior byte-identical.
"""
from pathlib import Path

HERE = Path(__file__).parent
src = (HERE / "llama_simple_mlp_orig.py").read_text(encoding="utf-8")

EDITS = [
    # ---- imports
    ("from typing import Literal, get_args\n",
     "from typing import Literal, get_args, override\n\nimport equinox as eqx\n"),
    ("from jax.typing import DTypeLike\n",
     "from jax.sharding import NamedSharding\nfrom jax.sharding import PartitionSpec as P\n"
     "from jax.typing import DTypeLike\n"),
    ("from param_decomp.core import family\n",
     "from param_decomp.core import family\nfrom param_decomp.core.axes import Axes\n"
     "from param_decomp.core.placement import PlacementRules\n"
     "from param_decomp.core.pytree import ShardingTree\n"
     "from param_decomp.sequence import SequenceLayout\n"
     "from param_decomp.target_ports.llama import apply_rope, repeat_kv, rope_cos_sin\n"),
    # ---- config fields
    ("    rms_norm_eps: float\n    n_ctx: int\n\n",
     "    rms_norm_eps: float\n    n_ctx: int\n    tie_word_embeddings: bool = True\n"
     "    attention_sinks: bool = False\n\n"),
    ("    assert raw[\"rotary_adjacent_pairs\"] is False, \"adjacent-pair rotary unsupported\"\n",
     "    assert raw[\"rotary_adjacent_pairs\"] is False, \"adjacent-pair rotary unsupported\"\n"
     "    tie_word_embeddings = raw.get(\"tie_word_embeddings\", True)\n"
     "    attention_sinks = raw.get(\"attention_sinks\", False)\n"
     "    assert isinstance(tie_word_embeddings, bool), tie_word_embeddings\n"
     "    assert isinstance(attention_sinks, bool), attention_sinks\n"),
    ("        n_ctx=int(raw[\"n_ctx\"]),  # pyright: ignore[reportArgumentType]\n    )\n",
     "        n_ctx=int(raw[\"n_ctx\"]),  # pyright: ignore[reportArgumentType]\n"
     "        tie_word_embeddings=tie_word_embeddings,\n"
     "        attention_sinks=attention_sinks,\n    )\n"),
    # ---- sink attention class + per-config attention construction
    ("def _layer_from_weights(\n",
     '''class AttentionSinkFrozenAttn(FrozenAttn):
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
'''),
    ('''        attn=FrozenAttn(
            wq=get(f"h.{layer_idx}.attn.q_proj.weight"),
            wk=get(f"h.{layer_idx}.attn.k_proj.weight"),
            wv=get(f"h.{layer_idx}.attn.v_proj.weight"),
            wo=get(f"h.{layer_idx}.attn.o_proj.weight"),
            n_head=cfg.n_head,
            n_kv_head=cfg.n_kv_head,
            head_dim=cfg.head_dim,
            n_rep=cfg.n_rep,
            implementation=attention_implementation,
        ),
''', "        attn=_attn_from_weights(get, layer_idx, cfg, attention_implementation),\n"),
    # ---- untied head: build_decomposed_simple_mlp takes lm_head; both loaders pass it
    ("    norm: Array,\n    cfg: LlamaSimpleMLPConfig,\n    sites: tuple[SiteSpec, ...],\n"
     "    output_edge: OutputEdge,\n) -> TransformerDecomposedModel:\n",
     "    norm: Array,\n    cfg: LlamaSimpleMLPConfig,\n    sites: tuple[SiteSpec, ...],\n"
     "    output_edge: OutputEdge,\n    lm_head: Array | TiedHead | None = None,\n"
     ") -> TransformerDecomposedModel:\n"),
    ("        lm_head=TiedHead(),\n", "        lm_head=TiedHead() if lm_head is None else lm_head,\n"),
]
for old, new in EDITS:
    n = src.count(old)
    assert n == 1, (n, old[:80])
    src = src.replace(old, new)

# both loaders (target_from_weights + load_decomposed_lm_from_pretrain_cache) end with
# `output_edge=output_edge,\n    )`; give each the authored head
old = "        sites=all_site_specs(cfg),\n        output_edge=output_edge,\n    )\n"
assert src.count(old) == 1
src = src.replace(old, "        sites=all_site_specs(cfg),\n        output_edge=output_edge,\n"
                       "        lm_head=_head(get, cfg),\n    )\n")
old = "        sites=sites,\n        output_edge=output_edge,\n    )\n"
assert src.count(old) == 1
src = src.replace(old, "        sites=sites,\n        output_edge=output_edge,\n"
                       "        lm_head=_head(get, cfg),\n    )\n")
src += '''

def _head(get: WeightGetter, cfg: LlamaSimpleMLPConfig) -> Array | TiedHead:
    return TiedHead() if cfg.tie_word_embeddings else get("lm_head.weight")


import param_decomp.targets.transformer as _transformer  # noqa: E402  (constrain_activation)
'''
(HERE / "llama_simple_mlp.py").write_text(src, encoding="utf-8", newline="\n")
print("patched OK")
