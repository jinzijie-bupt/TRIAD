"""Average two checkpoints of the same model: theta = theta_R + alpha * (theta_L - theta_R).

  python train/average_weights.py R_DIR L_DIR OUT_DIR --alpha 0.5
TRIAD uses R = the RL model and L = the soft-target SFT model. The average is taken in fp32 and stored in the original
dtype; config, tokenizer and file layout are copied from L.
"""
import argparse
import json
import os
import shutil
import struct
import sys

import torch

DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64, "I64": torch.int64,
      "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8, "BOOL": torch.bool}
FLOATS = {"BF16", "F16", "F32", "F64"}


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        raw = f.read(n)
    h = json.loads(raw)
    h.pop("__metadata__", None)
    return n, raw, h


def read_tensor(f, base, info):
    a, b = info["data_offsets"]
    if b == a:
        return torch.empty(info["shape"], dtype=DT[info["dtype"]])
    f.seek(base + a)
    buf = bytearray(f.read(b - a))
    if len(buf) != b - a:
        raise IOError("short read")
    return torch.frombuffer(buf, dtype=DT[info["dtype"]]).reshape(info["shape"])


def to_bytes(t):
    return t.contiguous().view(torch.uint8).numpy().tobytes() if t.numel() else b""


def average_file(r_path, l_path, out_path, alpha):
    rn, _, rh = header(r_path)
    ln, lraw, lh = header(l_path)
    if set(rh) != set(lh):
        raise SystemExit(f"{os.path.basename(l_path)}: tensor names differ between R and L")
    bad = [k for k in lh if rh[k]["shape"] != lh[k]["shape"] or rh[k]["dtype"] != lh[k]["dtype"]]
    if bad:
        raise SystemExit(f"{len(bad)} tensors differ in shape or dtype, e.g. {bad[:5]}")
    order = sorted(lh, key=lambda k: lh[k]["data_offsets"][0])
    pos = 0
    for k in order:  # L's data must be contiguous because its header is written verbatim
        a, b = lh[k]["data_offsets"]
        if a != pos:
            raise SystemExit(f"L layout not contiguous at {k}")
        pos = b
    n_float = n_copy = 0
    with open(r_path, "rb") as rf, open(l_path, "rb") as lf, open(out_path, "wb") as fo:
        fo.write(struct.pack("<Q", ln))
        fo.write(lraw)
        for k in order:
            info = lh[k]
            tr, tl = read_tensor(rf, 8 + rn, rh[k]), read_tensor(lf, 8 + ln, info)
            if info["dtype"] in FLOATS:
                r, line = tr.to(torch.float32), tl.to(torch.float32)
                out = to_bytes((r + alpha * (line - r)).to(DT[info["dtype"]]))
                n_float += 1
            else:
                out = to_bytes(tl)
                if out != to_bytes(tr):
                    raise SystemExit(f"non-float tensor {k} differs between R and L")
                n_copy += 1
            if len(out) != info["data_offsets"][1] - info["data_offsets"][0]:
                raise SystemExit(f"size mismatch at {k}")
            fo.write(out)
    if os.path.getsize(out_path) != os.path.getsize(l_path):
        raise SystemExit(f"{out_path}: size differs from L")
    return n_float, n_copy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("r_dir")
    ap.add_argument("l_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if os.path.exists(a.out_dir):
        sys.exit(f"{a.out_dir} exists")
    shards = sorted(f for f in os.listdir(a.l_dir) if f.endswith(".safetensors"))
    if not shards:
        sys.exit(f"no .safetensors files in {a.l_dir}")
    missing = [f for f in shards if not os.path.isfile(os.path.join(a.r_dir, f))]
    if missing or sorted(f for f in os.listdir(a.r_dir) if f.endswith(".safetensors")) != shards:
        sys.exit(f"R and L have different safetensors files (missing in R: {missing})")
    tmp = a.out_dir + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    total = [0, 0]
    for f in shards:
        nf, nc = average_file(os.path.join(a.r_dir, f), os.path.join(a.l_dir, f), os.path.join(tmp, f), a.alpha)
        total[0] += nf
        total[1] += nc
        print(f"{f}: {nf} float tensors averaged, {nc} non-float tensors copied", flush=True)
    for f in sorted(os.listdir(a.l_dir)):
        src = os.path.join(a.l_dir, f)
        if f.endswith(".safetensors") or not os.path.isfile(src):
            continue
        shutil.copyfile(src, os.path.join(tmp, f))
    os.rename(tmp, a.out_dir)
    print(f"wrote {a.out_dir}: alpha {a.alpha}, {total[0]} float tensors averaged, {total[1]} copied", flush=True)


if __name__ == "__main__":
    main()
