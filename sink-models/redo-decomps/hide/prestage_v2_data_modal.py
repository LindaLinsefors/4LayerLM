"""Stage format-version-2 copies of the prestaged Pile shards for param-decomp commit
7b1197d (needed by decomposition "J", the G-model/H-recipe swap run).

The newer reader requires a format_version-2 meta.json (+ preprocessing_name). The
llama_simple_mlp target is TOKEN-ONLY at that commit: its shards must hold exactly int32
`input_ids` (a `document_ids` column is refused -- "this target does not support
document-aware inputs"). Every 513-token row is then one unsegmented sequence: plain causal
attention over the whole row, positions 0..511 -- exactly how t-freqtest47 was pretrained
and how G was decomposed (and how H's own compute_ci.py runs its rows). Row groups are
preserved. (A first version added document_ids = 0; rerunning overwrites those shards.)

One container per shard, in parallel (~107 shards, CPU only):
  modal run sink-models/redo-decomps/hide/prestage_v2_data_modal.py
"""

import modal

app = modal.App("prestage-v2-data")
vol = modal.Volume.from_name("vpd-4layer")
image = modal.Image.debian_slim(python_version="3.12").pip_install("pyarrow", "numpy")
SRC = "/data/sink-models/datasets"
DIRS = {"pile_neox_tok_512": "pile_neox_tok_512_v2", "pile_neox_tok_512_val": "pile_neox_tok_512_v2_val"}


@app.function(image=image, volumes={"/data": vol}, cpu=2, memory=16384, timeout=3600)
def convert(src_dir: str, name: str) -> str:
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq

    src = Path(SRC) / src_dir / name
    dst = Path(SRC) / DIRS[src_dir] / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(src)
    tmp = dst.with_suffix(".tmp")
    writer = None
    n = 0
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=["input_ids"])
        ids = t.column("input_ids").combine_chunks()
        if ids.type.value_type != pa.int32():
            ids = ids.cast(type(ids.type)(pa.int32()) if not pa.types.is_fixed_size_list(ids.type)
                           else pa.list_(pa.int32(), ids.type.list_size))
        out = pa.table({"input_ids": ids})
        if writer is None:
            writer = pq.ParquetWriter(tmp, out.schema)
        writer.write_table(out, row_group_size=len(out))
        n += len(out)
    writer.close()
    tmp.rename(dst)
    vol.commit()
    return f"{name}: {n} rows, {pf.num_row_groups} row groups"


@app.function(image=image, volumes={"/data": vol}, timeout=600)
def write_meta() -> str:
    import json
    from pathlib import Path

    for src_dir, dst_dir in DIRS.items():
        old = json.loads((Path(SRC) / src_dir / "meta.json").read_text())
        meta = dict(old, format_version=2,
                    preprocessing_name="danbraunai/pile-uncopyrighted-tok-shuffled (unsegmented, input_ids only)")
        (Path(SRC) / dst_dir / "meta.json").write_text(json.dumps(meta) + "\n")
    vol.commit()
    return "meta written"


@app.function(image=image, volumes={"/data": vol}, timeout=600)
def list_shards() -> list:
    from pathlib import Path

    return [(d, p.name) for d in DIRS for p in sorted((Path(SRC) / d).glob("*.parquet"))]


@app.local_entrypoint()
def main() -> None:
    jobs = list_shards.remote()
    print(f"{len(jobs)} shards")
    for r in convert.starmap(jobs):
        print(r)
    print(write_meta.remote())
