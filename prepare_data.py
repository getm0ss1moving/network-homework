"""在训练开始前将三个客户端数据文件各切成两份，保留索引和校验值。"""

import argparse
import hashlib
from pathlib import Path

import torch
from common import load_dataset, setup, write_json

ROOT = Path(__file__).resolve().parent


def split_data(source, output):
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"method": "每个原文件按原索引前半/后半互斥切分，无重采样", "shards": []}
    for i in range(1, 4):
        path = source / f"client{i}_data.pt"
        x, y = load_dataset(path).tensors
        if len(x) != 20000:
            raise ValueError(f"{path} 应含 20000 条训练数据，实际有 {len(x)} 条")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        half = len(x) // 2
        for part, (a, b) in enumerate(((0, half), (half, len(x)))):
            cid = f"client{2 * i - 1 + part}"
            dst = output / f"{cid}_data.pt"
            torch.save({"images": x[a:b].clone(), "labels": y[a:b].clone()}, dst)
            manifest["shards"].append(
                {
                    "client_id": cid,
                    "source": path.name,
                    "source_sha256": digest,
                    "start_inclusive": a,
                    "end_exclusive": b,
                    "samples": b - a,
                    "label_counts": torch.bincount(y[a:b], minlength=10).tolist(),
                    "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
                }
            )
    manifest["total_samples"] = sum(s["samples"] for s in manifest["shards"])
    write_json(output / "manifest.json", manifest)
    print(
        f"已生成 6 份互斥分片，共 {manifest['total_samples']} 条。清单 {output / 'manifest.json'}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True, help="新建分片目录")
    args = parser.parse_args()
    setup()
    split_data(args.source, args.output)
