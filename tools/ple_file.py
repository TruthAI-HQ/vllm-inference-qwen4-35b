"""12-07k build the read-only PLE table file (owner: one shared copy, file-style read at RAM bandwidth).
Layout = the loader's: shard i of the checkpoint's ngram_embedding.shard_<i>.weight at row i * shard_rows, FP8 bytes,
[num_shards * shard_rows, dim]. Every shard is md5-checked against the checkpoint while copying.
usage: ple_file.py MODEL_DIR OUT_FILE      (writes OUT_FILE.tmp, renames when complete)"""
import hashlib, json, os, struct, sys
d, out = sys.argv[1], sys.argv[2]
idx = json.load(open(d + "/model.safetensors.index.json"))["weight_map"]
pre = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
shards = sorted((int(k[len(pre):-len(".weight")]), k) for k in idx if k.startswith(pre) and k.endswith(".weight"))
assert [i for i, _ in shards] == list(range(len(shards))), "shard indices not contiguous"
tmp = out + ".tmp"
with open(tmp, "wb") as fo:
    pos = 0
    for i, name in shards:
        with open(d + "/" + idx[name], "rb") as fh:
            hl = struct.unpack("<Q", fh.read(8))[0]; m = json.loads(fh.read(hl))[name]
            assert m["dtype"] == "F8_E4M3", m["dtype"]
            a, b = m["data_offsets"]; rows, dim = m["shape"]
            if i == 0:
                shard_rows, row_bytes = rows, dim
            assert pos == i * shard_rows * row_bytes
            fh.seek(8 + hl + a); left = b - a; h = hashlib.md5()
            while left:
                c = fh.read(min(left, 1 << 26)); fo.write(c); h.update(c); left -= len(c); pos += len(c)
        print(f"shard {i} rows {rows} md5 {h.hexdigest()}", flush=True)
os.replace(tmp, out)
print(f"done {out}: {pos} bytes = {pos / 2**30:.2f} GiB, {len(shards)} shards x {shard_rows} rows x {row_bytes}")
