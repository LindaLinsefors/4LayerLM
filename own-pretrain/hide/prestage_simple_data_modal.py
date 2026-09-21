"""Prestage a tokenized SimpleStories dataset for the param-decomp pretrainer.

Builds, on volume vpd-4layer (data_root /data/sink-models, like pile_neox_tok_512):
  datasets/simplestories_tok_512/      train-00000.parquet + meta.json
  datasets/simplestories_tok_512_val/  val-00000.parquet   + meta.json

Format = the trainer's store: one `input_ids` column of int32 513-token rows
(the loader truncates to seq_len 512), row groups of 8,192 rows >= the 64-row
global batch. Rows are the standard packing: every story tokenized with the
simple_2l WordPiece tokenizer (which appends [EOS], id 1, per its template
post-processor — asserted in-job), concatenated, chunked to 513, remainder
dropped. Same packing as the original simple_2l pretrain (EOS document
boundaries mid-row, like the pile rows).

The tokenizer ships with the job from the local copy
prev_paper/models/simplestories_2layer/tokenizer.json (the exact simple_2l one).

Run:  PYTHONUTF8=1 PYTHONIOENCODING=utf-8 modal run own-pretrain/hide/prestage_simple_data_modal.py
"""

from pathlib import Path

import modal

app = modal.App("own-pretrain-simple-prestage")
vol = modal.Volume.from_name("vpd-4layer")

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "datasets", "tokenizers", "pyarrow", "numpy")
if modal.is_local():  # module scope also runs in the container, where these parents don't exist
    TOKENIZER = (Path(__file__).parents[2] / "prev_paper" / "models" / "simplestories_2layer"
                 / "target_model_gf6rbga0" / "tokenizer.json")
    image = image.add_local_file(TOKENIZER, "/root/tokenizer.json")

DS = "SimpleStories/SimpleStories"
OUT = {"train": "/data/sink-models/datasets/simplestories_tok_512",
       "test": "/data/sink-models/datasets/simplestories_tok_512_val"}
FNAME = {"train": "train-00000.parquet", "test": "val-00000.parquet"}
META = '{"seq_len":512,"tokenizer_name":"SimpleStories/test-SimpleStories-gpt2-1.25M"}\n'
ROW = 513
ROW_GROUP = 8192
EOS = 1


@app.function(image=image, volumes={"/data": vol}, cpu=16, memory=32768, timeout=7200)
def build(split: str) -> str:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import load_dataset
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file("/root/tokenizer.json")
    probe = tok.encode("The cat sat.").ids
    assert probe[-1] == EOS, f"tokenizer did not append [EOS]: {probe}"

    ds = load_dataset(DS, split=split)
    stories = ds["story"]
    print(f"{split}: {len(stories)} stories", flush=True)

    chunks = []
    B = 20_000
    for i in range(0, len(stories), B):
        encs = tok.encode_batch(stories[i : i + B])
        chunks.extend(np.asarray(e.ids, np.int32) for e in encs)
        print(f"tokenized {min(i + B, len(stories))}/{len(stories)}", end="\r", flush=True)
    flat = np.concatenate(chunks)
    n_rows = len(flat) // ROW
    rows = flat[: n_rows * ROW].reshape(n_rows, ROW)
    assert rows.max() < 4019 and rows.min() >= 0
    print(f"\n{split}: {len(flat):,} tokens -> {n_rows:,} rows of {ROW}", flush=True)

    out = Path(OUT[split])
    out.mkdir(parents=True, exist_ok=True)
    table = pa.table({"input_ids": pa.array(list(rows), type=pa.list_(pa.int32()))})
    pq.write_table(table, out / FNAME[split], row_group_size=ROW_GROUP)
    (out / "meta.json").write_text(META)
    vol.commit()

    md = pq.ParquetFile(out / FNAME[split]).metadata
    return (f"{split}: {n_rows:,} rows, {md.num_row_groups} row groups, "
            f"{(out / FNAME[split]).stat().st_size / 1e6:.0f} MB")


@app.local_entrypoint()
def main() -> None:
    for r in build.map(["train", "test"]):
        print(r)
