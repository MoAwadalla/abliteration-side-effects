"""Partial abliteration: stock + alpha * (abliterated - stock), tensor by tensor.

    python blend.py STOCK_DIR ABLITERATED_DIR OUT_DIR ALPHA [--files-from DIR]

alpha = 0 gives the stock weights, alpha = 1 the abliterated ones, and values in
between scale the abliteration edit. The output keeps the abliterated model's
tensor set; config, tokenizer and template files come from --files-from (default:
the abliterated folder). Both inputs must be full-precision safetensors, sharded or
single-file. Tensors are read one at a time from disk and written in ~4 GB shards,
so memory stays far below model size.
"""

import json
import shutil
import struct
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

NP = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32,
      "I16": np.int16, "I8": np.int8, "U8": np.uint8, "BOOL": np.bool_}
SHARD_BYTES = 4 * 1024**3


def tensor_index(folder):
    """key -> (file, header entry, data start) for every tensor in a folder."""
    idx = folder / "model.safetensors.index.json"
    files = sorted(set(json.loads(idx.read_text())["weight_map"].values())) if idx.exists() \
        else sorted(p.name for p in folder.glob("*.safetensors"))
    out = {}
    for name in files:
        with open(folder / name, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        hdr.pop("__metadata__", None)
        for k, v in hdr.items():
            out[k] = (folder / name, v, 8 + n)
    return out


def read(entry):
    path, info, base = entry
    start, end = info["data_offsets"]
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=base + start, shape=(end - start,)) \
        if end > start else np.zeros(0, np.uint8)
    if info["dtype"] == "BF16":
        arr = mx.view(mx.array(np.frombuffer(raw, dtype=np.uint16)), mx.bfloat16)
    else:
        arr = mx.array(np.frombuffer(raw, dtype=NP[info["dtype"]]))
    return arr.reshape(info["shape"])


def main():
    args = sys.argv[1:]
    files_from = None
    if "--files-from" in args:
        i = args.index("--files-from")
        files_from = Path(args[i + 1]).expanduser()
        del args[i:i + 2]
    if len(args) != 4:
        sys.exit(__doc__)
    stock, abl, out = (Path(p).expanduser() for p in args[:3])
    alpha = float(args[3])
    files_from = files_from or abl

    s_idx, a_idx = tensor_index(stock), tensor_index(abl)
    missing = sorted(k for k in a_idx if k not in s_idx)
    if missing:
        sys.exit(f"{len(missing)} abliterated tensors have no stock counterpart, e.g. {missing[:3]}")
    print(f"alpha={alpha}: {len(a_idx)} tensors ({len(set(s_idx) - set(a_idx))} stock-only tensors left out)")

    out.mkdir(parents=True, exist_ok=False)
    shards, cur, cur_bytes, changed, widened = [], {}, 0, 0, 0

    def flush():
        nonlocal cur, cur_bytes
        if cur:
            name = f"part-{len(shards):05d}.safetensors"
            mx.save_safetensors(str(out / name), cur, metadata={"format": "pt"})
            shards.append((name, list(cur)))
            cur, cur_bytes = {}, 0

    for k in sorted(a_idx):
        s_info, a_info = s_idx[k][1], a_idx[k][1]
        if s_info["shape"] != a_info["shape"]:
            sys.exit(f"{k}: stock {s_info['shape']} vs abliterated {a_info['shape']}")
        s, a = read(s_idx[k]), read(a_idx[k])
        if s.dtype != a.dtype:
            # Some abliteration tools save everything in bf16, while the stock checkpoint
            # keeps a few tensors in float32 (Qwen3.5's linear-attention A_log and norm).
            # float32 holds every bf16 and f16 value exactly, so blending and storing
            # these in float32 keeps both ends exact: alpha 0 = stock, alpha 1 = abliterated.
            if not all(mx.issubdtype(x.dtype, mx.floating) for x in (s, a)):
                sys.exit(f"{k}: stock {s_info['dtype']} vs abliterated {a_info['dtype']}")
            s, a = s.astype(mx.float32), a.astype(mx.float32)
            widened += 1
        if mx.array_equal(s, a).item():
            v = a
        else:
            changed += 1
            if alpha == 0:
                v = s
            elif alpha == 1:
                v = a
            else:
                s32 = s.astype(mx.float32)
                v = (s32 + alpha * (a.astype(mx.float32) - s32)).astype(a.dtype)
        mx.eval(v)
        cur[k] = v
        cur_bytes += v.nbytes
        if cur_bytes >= SHARD_BYTES:
            flush()
    flush()

    n = len(shards)
    weight_map = {}
    for i, (name, keys) in enumerate(shards):
        final = f"model-{i + 1:05d}-of-{n:05d}.safetensors"
        (out / name).rename(out / final)
        weight_map.update({k: final for k in keys})
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2))
    for p in files_from.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name != "model.safetensors.index.json" \
                and not p.name.startswith("."):
            shutil.copy2(p, out / p.name)
    print(f"done: {changed} of {len(a_idx)} tensors differ between stock and abliterated; "
          f"scaled by {alpha}; {widened} stored in float32 because the two dtypes differ; "
          f"{n} shards; support files from {files_from.name}")


if __name__ == "__main__":
    main()
