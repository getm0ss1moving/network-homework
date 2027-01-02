"""Generate the Wi-Fi presentation from one validated training run."""

import argparse
import base64
from html import escape
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile


ASSETS = Path(__file__).resolve().parent
PROJECT_ROOT = ASSETS.parent
LATEST = PROJECT_ROOT / "runs" / "wifi_latest.html"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_network(output):
    evidence = read_json(output / "wifi_evidence.json")
    summary = read_json(output / "summary.json")
    metrics = read_json(output / "metrics.json")["rounds"]
    with (output / "server.log").open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream if line.strip()]
    rounds = []
    for row in metrics:
        records = [
            event
            for event in events
            if event.get("round") == row["round"]
            and event["event"] in ("broadcast", "update_received")
        ]
        if len(records) != 6:
            raise ValueError(f"第 {row['round']} 轮缺少收发明细。")
        rounds.append(
            {
                "round": row["round"],
                "accuracy": row["accuracy"],
                "samples": row["samples"],
                "peers": [
                    {
                        "name": node["id"],
                        "train": node["client_metrics"]["train_s"],
                        "rx": node["receive"]["receive_s"],
                    }
                    for node in sorted(row["nodes"], key=lambda n: n["id"])
                ],
                "records": records,
            }
        )

    # The original single-round launcher saved just round1_aggregation.
    verified_rounds = evidence.get("round_count")
    if (
        verified_rounds is None
        and evidence.get("round1_aggregation", {}).get("round") == 1
    ):
        verified_rounds = 1
    if (
        not rounds
        or len(rounds) != verified_rounds
        or rounds[-1]["accuracy"] != evidence["test_accuracy"]
        or rounds[-1]["accuracy"] != summary["final_accuracy"]
    ):
        raise ValueError("训练日志、评估结果或跨设备验收记录不一致。")
    return {
        "rounds": rounds,
        "connections": {"client3": evidence["client3_peer_ip"]},
        "host": evidence["mac_ip"],
        "port": summary["config"]["port"],
        "summary": summary,
    }


def predictions(project, output, summary):
    sys.path.insert(0, str(project))
    try:
        import torch
        from common import load_dataset, setup, state_hash
        from model import build_model

        setup()
        model = build_model()
        state = torch.load(
            output / "final_model.pt", map_location="cpu", weights_only=True
        )
        if state_hash(state) != summary["model_sha256"]:
            raise ValueError("最终模型摘要与本轮记录不同。")
        model.load_state_dict(state)
        model.eval()
        images, labels = load_dataset(project / "data" / "test_data.pt").tensors
        with torch.inference_mode():
            logits = torch.cat([model(batch) for batch in images.split(512)])
            predicted = logits.argmax(1)
            confidence = logits.softmax(1).gather(1, predicted[:, None]).squeeze(1)
        errors = (labels != predicted).nonzero().flatten().tolist()
        if (
            len(labels) != summary["test_samples"]
            or (len(labels) - len(errors)) / len(labels) != summary["final_accuracy"]
        ):
            raise ValueError("最终模型重新推理的准确率与训练记录不一致。")

        def sample(index):
            image = images[index, 0]
            scale = (image.max() - image.min()).clamp_min(1e-9)
            gray = ((image - image.min()) * (255 / scale)).round().byte()
            return {
                "i": index,
                "label": int(labels[index]),
                "pred": int(predicted[index]),
                "conf": float(confidence[index]),
                "pixels": base64.b64encode(gray.numpy().tobytes()).decode("ascii"),
            }

        return {
            "first": [sample(i) for i in range(min(20, len(labels)))],
            "errors": [sample(i) for i in errors[:20]],
            "total": len(labels),
            "wrong": len(errors),
        }
    finally:
        sys.path.pop(0)


def write_page(path, page):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(page)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def publish(output, project, open_browser=True):
    output = output.resolve()
    network = read_network(output)
    summary = network.pop("summary")
    data = predictions(project, output, summary)
    data["network"] = network
    rounds = network["rounds"]
    score_cards = "".join(
        f'<div class="{"final-round" if row is rounds[-1] else "round"}">'
        f"第 {row['round']} 轮<b>{row['accuracy']:.2%}</b></div>"
        for row in rounds
    )
    counters = (
        f"<div>完整测试集 · 正确数<b>{data['total'] - data['wrong']:,} / {data['total']:,}</b></div>"
        f"<div>{len(rounds)} 轮双向流量<b>{summary['network_wire_bytes'] / 1e6:.3f} MB</b></div>"
        f"<div>训练与评估<b>{summary['elapsed_s']:.2f} s</b></div>"
    )
    buttons = "".join(
        f'<button type="button" data-round="{index}">第 {row["round"]} 轮</button>'
        for index, row in enumerate(rounds)
    )
    page = (ASSETS / "showcase.template.html").read_text(encoding="utf-8")
    fields = {
        "@WIFI_DATA@": json.dumps(
            data, ensure_ascii=False, separators=(",", ":")
        ).replace("<", "\\u003c"),
        "@WIFI_SCORES@": score_cards + counters,
        "@WIFI_ROUND_BUTTONS@": buttons,
        "@WIFI_RUN@": escape(output.name),
    }
    for key, value in fields.items():
        if page.count(key) != 1:
            raise ValueError(f"展示模板缺少字段 {key}。")
        page = page.replace(key, value, 1)

    presentation = output / "展示.html"
    write_page(presentation, page)
    LATEST.parent.mkdir(parents=True, exist_ok=True)
    write_page(LATEST, page)
    print(f"本次展示页已生成：{presentation}")
    if open_browser:
        try:
            subprocess.run(["/usr/bin/open", str(presentation)], check=True)
        except (OSError, subprocess.CalledProcessError):
            print(f"浏览器未自动打开，请手动打开：{presentation}", file=sys.stderr)
    return presentation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="含 wifi_evidence.json 的实验目录")
    parser.add_argument("--no-open", action="store_true", help="生成页面后留在终端")
    args = parser.parse_args()
    publish(args.run, PROJECT_ROOT, open_browser=not args.no_open)


if __name__ == "__main__":
    main()
