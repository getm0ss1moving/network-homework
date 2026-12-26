"""从实测日志、分片和最终模型重新验收，失败时以非零状态退出。"""

import argparse
import csv
import json
from pathlib import Path

import torch

from common import evaluate, load_dataset, setup, state_hash
from retest import ROOT, plan, data_profile

TRAFFIC = ("upload_wire_bytes", "download_wire_bytes", "ack_wire_bytes")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def events(path, name):
    return [
        e
        for line in (path / f"{name}.log").read_text(encoding="utf8").splitlines()
        if line.strip() and (e := json.loads(line))
    ]


def require(ok, label):
    if not ok:
        raise ValueError(f"复核未通过 — {label}")


def check_ring(path):
    sent = [
        e
        for i in range(1, 4)
        for e in events(path, f"client{i}")
        if e["event"] == "ring_sent"
    ]
    routes = sorted((e["round"], e["node"], e["to"]) for e in sent)
    require(
        routes == [(r, i, i % 3 + 1) for r in (1, 2, 3) for i in (1, 2, 3)], "环形路径"
    )
    require(all(e["metrics"]["examples_seen"] == 20000 for e in sent), "环形样本数")
    return sum(e["wire_bytes"] for e in sent)


def check_shards(path, data):
    folder = path / "six_clients"
    shards = read(folder / "manifest.json")["shards"]
    require(len(shards) == 6, "分片数")
    for i in range(3):
        original = load_dataset(data / f"client{i + 1}_data.pt")
        for j in range(2):
            cid = f"client{2 * i + j + 1}"
            copy = load_dataset(folder / f"{cid}_data.pt")
            require(
                shards[2 * i + j]["client_id"] == cid
                and all(
                    torch.equal(a[j * 10000 : (j + 1) * 10000], b)
                    for a, b in zip(original.tensors, copy.tensors)
                ),
                cid + " 分片内容",
            )


def check_layer(row, ids, count):
    require(
        not row.get("skipped")
        and sorted(row["participants"]) == ids
        and row["samples"] == count * len(ids),
        f"第 {row['round']} 轮聚合 {ids}",
    )
    require(
        sorted(n["id"] for n in row["nodes"]) == ids
        and all(n["samples"] == count for n in row["nodes"]),
        "参与者权重",
    )
    require(all(row[k] > 0 for k in TRAFFIC), "双向流量记录")
    return [row]


def check_aggregation(path, rows, data):
    hierarchy = path.name == "hierarchical"
    drop = path.name == "straggler"
    server = events(path, "server")
    if hierarchy:
        check_shards(path, data)
    if drop:
        require(
            any(
                e["event"] == "delay_injected" and e["seconds"] == 5 and e["round"] == 1
                for e in events(path, "client3")
            ),
            "首轮延迟",
        )
        require(
            any(
                e["event"] in ("client_failed", "client_timeout")
                and e["client_id"] == "client3"
                and e["round"] == 1
                and "tim" in e.get("reason", "timeout").lower()
                for e in server
            )
            and rows[0]["dropped"] == ["client3"],
            "慢节点超时",
        )
    layers = []
    for r in rows:
        if hierarchy:
            layers.extend(check_layer(r, ["edge1", "edge2"], 30000))
            for node in r["nodes"]:
                start = 1 if node["id"] == "edge1" else 4
                layers.extend(
                    check_layer(
                        node["client_metrics"],
                        [f"client{i}" for i in range(start, start + 3)],
                        10000,
                    )
                )
        else:
            ids = ["client1", "client2"] if drop else ["client1", "client2", "client3"]
            layers.extend(check_layer(r, ids, 2000 if drop else 20000))
    for kind, field in (("broadcast", TRAFFIC[1]), ("update_received", TRAFFIC[0])):
        frames = [e for e in server if e["event"] == kind]
        for r in rows:
            selected = [e for e in frames if e["round"] == r["round"]]
            require(
                sum(e["wire_bytes"] for e in selected) == r[field], kind + " 字节数"
            )
            require(
                all(
                    e["wire_bytes"] > e["payload_bytes"] > 0 and e["duration_s"] >= 0
                    for e in selected
                ),
                kind + " 日志",
            )
    return sum(r[TRAFFIC[0]] for r in layers), sum(
        r[k] for r in layers for k in TRAFFIC
    )


def check_case(path, data, test, opts):
    launch = read(path / "launch.json")
    config = launch["config"]
    params = iter(opts)
    for arg in params:
        field = arg[2:].replace("-", "_")
        value = True if arg in ("--error-feedback", "--straggler") else next(params)
        require(config[field] == type(config[field])(value), field)
    name = path.name
    count = {"hierarchical": 9, "ring": 3}.get(name, 4)
    processes = launch["processes"]
    require(
        len(processes) == len({p["pid"] for p in processes}) == count,
        name + " 独立进程数",
    )
    rows = read(path / "metrics.json")["rounds"]
    s = read(path / "summary.json")
    require(
        [r["round"] for r in rows] == [1, 2, 3]
        and all(r["test_samples"] == 10000 for r in rows),
        name + " 测试轮次",
    )
    state = torch.load(path / "final_model.pt", map_location="cpu", weights_only=True)
    result = evaluate(state, test)
    require(
        state_hash(state) == s["model_sha256"]
        and result["accuracy"] == s["final_accuracy"] == rows[-1]["accuracy"]
        and result["confusion_matrix"] == rows[-1]["confusion_matrix"],
        name + " 最终模型复评",
    )
    if name != "straggler":
        require(result["accuracy"] > 0.85, name + " 准确率须高于 85%")
    if name == "ring":
        up, total = None, check_ring(path)
    else:
        up, total = check_aggregation(path, rows, data)
    return {
        "case": name,
        "processes": count,
        "accuracy": result["accuracy"],
        "elapsed_s": s["elapsed_s"],
        "upload_B": up,
        "total_B": total,
        "model_sha256": s["model_sha256"],
    }


def verify_suite(folder, data):
    setup()
    book = read(folder / "runbook.json")
    cases = plan(book["suite"] == "full")
    require(
        book["cases"] == cases and book["datasets"] == data_profile(data),
        "实验清单和课程数据",
    )
    test = load_dataset(data / "test_data.pt")
    require(len(test) == 10000, "测试集大小")
    results = {k: check_case(folder / k, data, test, v) for k, v in cases.items()}
    for name, row in results.items():
        if name.startswith("gzip_"):
            require(
                row["model_sha256"]
                == results[name.replace("gzip_", "fp32_")]["model_sha256"],
                name + " 无损还原",
            )
    demo = read(folder / "inference.json")
    require(
        len(demo) == 20
        and all(
            r["index"] == i
            and r["label"] == int(test[i][1])
            and 0 <= r["prediction"] < 10
            and 0 <= r["confidence"] <= 1
            for i, r in enumerate(demo)
        ),
        "固定前20条推理",
    )
    with (folder / "results.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results["fp32_42"]))
        writer.writeheader()
        writer.writerows(results.values())
    print(
        f"已复核 {len(results)} 组训练、最终模型及推理。汇总见 {folder / 'results.csv'}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    a = parser.parse_args()
    verify_suite(a.folder, a.data_dir)
