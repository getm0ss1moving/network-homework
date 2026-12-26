"""顺序启动真实 TCP 训练，保留每组的原始记录并验收。"""

import argparse
from datetime import datetime
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import torch
from common import load_dataset, setup, write_json
from fetch_data import SHA256, verify

ROOT = Path(__file__).resolve().parent
MODES = {
    "fp32": [],
    "gzip": ["--mode", "gzip"],
    "int8": ["--mode", "int8"],
    "ef": ["--mode", "int8", "--error-feedback"],
}


def plan(full):
    cases = {
        "fp32_42": [],
        "ring": ["--topology", "ring"],
        "hierarchical": ["--topology", "hierarchical"],
        "straggler": ["--straggler"],
    }
    for seed in [42, 43, 44] if full else [42]:
        for mode, opts in MODES.items():
            cases[f"{mode}_{seed}"] = [*opts, "--seed", str(seed)]
    if full:
        for rate in (10, 1):
            for mode, opts in MODES.items():
                cases[f"{mode}_b{rate}"] = [*opts, "--bandwidth-mbps", str(rate)]
    return cases


def data_profile(data):
    result = {}
    for name, digest in SHA256.items():
        verify(data / name)
        x, y = load_dataset(data / name).tensors
        result[name] = {
            "sha256": digest,
            "shape": list(x.shape),
            "labels": torch.bincount(y, minlength=10).tolist(),
            "range": [float(x.min()), float(x.max())],
        }
    return result


def execute(command, log):
    with log.open("x", encoding="utf8") as f:
        rc = subprocess.run(
            [sys.executable, *command], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT
        ).returncode
    if rc:
        raise SystemExit(
            f"返回码 {rc}，请检查 {log}\n{log.read_text(encoding='utf8')[-1500:]}"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=["core", "full"], default="core")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    setup()
    data = a.data_dir.resolve()
    start = datetime.now().astimezone()
    dest = (a.output or ROOT / "runs" / start.strftime("%Y%m%d_%H%M%S_%f")).resolve()
    if dest.exists():
        p.error("输出路径已存在，不能混用旧实验")
    cases = plan(a.suite == "full")
    profile = data_profile(data)
    dest.mkdir(parents=True)
    print(f"记录目录 {dest}", flush=True)
    write_json(
        dest / "runbook.json",
        {
            "suite": a.suite,
            "start": start.isoformat(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "system": platform.platform(),
            "datasets": profile,
            "cases": cases,
        },
    )
    execute(["-m", "unittest", "discover", "-s", "tests", "-v"], dest / "tests.log")
    for i, (name, opts) in enumerate(cases.items(), 1):
        print(f"{i:02}/{len(cases)}  {name}", flush=True)
        execute(
            ["run.py", "--output", dest / name, "--data-dir", data, *opts],
            dest / f"{name}.log",
        )
    execute(
        [
            "infer.py",
            "--model",
            dest / "fp32_42" / "final_model.pt",
            "--data",
            data / "test_data.pt",
            "--count",
            "20",
            "--output",
            dest / "inference.json",
        ],
        dest / "infer.log",
    )
    subprocess.run(
        [sys.executable, "verify_runs.py", dest, "--data-dir", data],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
