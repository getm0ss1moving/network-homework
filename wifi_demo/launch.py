"""在 Mac 启动跨设备训练，核对第三个客户端的来源和逐轮聚合证据。"""

import argparse
from datetime import datetime
import ipaddress
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from showcase import PROJECT_ROOT, publish

CLIENTS = ("client1", "client2", "client3")


def events_since(filename, offset):
    """读取完整日志行，并留下写到一半的行供下次读取。"""
    with filename.open("rb") as stream:
        stream.seek(offset)
        chunk = stream.read()
    complete_end = chunk.rfind(b"\n") + 1
    records = [
        json.loads(line) for line in chunk[:complete_end].splitlines() if line.strip()
    ]
    return records, offset + complete_end


def verify_training(output, host, rounds, samples_per_client):
    events, _ = events_since(output / "server.log", 0)
    registrations = {
        row["client_id"]: row for row in events if row["event"] == "registered"
    }
    if sorted(registrations) != list(CLIENTS):
        raise RuntimeError("服务器未收到全部三端注册。")
    if any(row["samples"] != samples_per_client for row in registrations.values()):
        raise RuntimeError(
            f"注册样本数与设置不一致，每端应为 {samples_per_client:,} 张。"
        )
    registration = registrations["client3"]
    round_evidence = []
    for number in range(1, rounds + 1):
        records = [row for row in events if row.get("round") == number]
        updates = [row for row in records if row["event"] == "update_received"]
        if sorted(row["client_id"] for row in updates) != list(CLIENTS):
            raise RuntimeError(f"第 {number} 轮未收到全部三端更新。")
        aggregation = next(
            (row for row in records if row["event"] == "aggregated"), None
        )
        if (
            aggregation is None
            or sorted(aggregation["participants"]) != list(CLIENTS)
            or aggregation["samples"] != 3 * samples_per_client
        ):
            raise RuntimeError(f"第 {number} 轮的三端聚合证据不完整。")
        evaluation = next(
            (row for row in records if row["event"] == "evaluation"), None
        )
        if evaluation is None or evaluation["test_samples"] != 10000:
            raise RuntimeError(f"第 {number} 轮缺少完整测试集评估。")
        round_evidence.append(
            {
                "round": number,
                "client3_update_received": next(
                    row for row in updates if row["client_id"] == "client3"
                ),
                "aggregation": aggregation,
                "evaluation": evaluation,
            }
        )
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if (
        summary["rounds"] != rounds
        or summary["test_samples"] != 10000
        or summary["final_accuracy"] != round_evidence[-1]["evaluation"]["accuracy"]
    ):
        raise RuntimeError("总结文件与训练记录不一致。")
    remote = ipaddress.IPv4Address(registration["address"][0])
    if remote.is_loopback or remote == host:
        raise RuntimeError("client3 的来源是本机地址，当前记录无法证明跨设备训练。")
    result = {
        "mac_ip": str(host),
        "client3_peer_ip": str(remote),
        "client3_registered": registration,
        "round_count": rounds,
        "samples_per_client": samples_per_client,
        "rounds": round_evidence,
        "client3_update_received": round_evidence[0]["client3_update_received"],
        "round1_aggregation": round_evidence[0]["aggregation"],
        "test_accuracy": summary["final_accuracy"],
        "test_samples": summary["test_samples"],
    }
    (output / "wifi_evidence.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"跨设备回传和聚合已核对。client3 来源 {remote}，连续 {rounds} 轮，每轮共 "
        f"{3 * samples_per_client:,} 张，最终测试准确率 {summary['final_accuracy']:.2%}。"
    )
    print("请用手机 Termux 日志和热点信息补充设备身份与连接方式。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=ipaddress.IPv4Address)
    parser.add_argument("port", type=int, nargs="?", default=9000)
    parser.add_argument("--full", action="store_true", help="用全部课程训练数据跑 3 轮")
    parser.add_argument(
        "--no-open", action="store_true", help="生成展示页后不自动打开浏览器"
    )
    args = parser.parse_args()
    os.chdir(PROJECT_ROOT)
    if (
        args.host.is_unspecified
        or args.host.is_multicast
        or not 1 <= args.port <= 65535
    ):
        parser.error("请填写 Mac 的 Wi-Fi IPv4 地址和有效端口。")
    for dataset in ("test_data.pt", "client1_data.pt", "client2_data.pt"):
        if not (Path("data") / dataset).is_file():
            parser.error(f"找不到 data/{dataset}")
    host, port = str(args.host), str(args.port)
    rounds = 3 if args.full else 1
    samples_per_client = 20000 if args.full else 2000
    limit = "0" if args.full else str(samples_per_client)
    prefix = "wifi_full_" if args.full else "wifi_"
    output = Path("runs") / datetime.now().strftime(prefix + "%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    processes = {}

    def start(name, script, *options):
        with (output / f"{name}.log").open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    script,
                    "--host",
                    host,
                    "--port",
                    port,
                    *options,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        processes[name] = proc

    def start_mac_clients():
        for name in CLIENTS[:2]:
            start(
                name,
                "client.py",
                "--client-id",
                name,
                "--data",
                f"data/{name}_data.pt",
                "--limit",
                limit,
                "--threads",
                "1",
                "--device",
                "cpu",
            )
        print(
            "\n现在把下面命令粘贴到手机 Termux。服务器监听后等待注册的时间为 90 秒。\n"
        )
        print(
            f"python -u client.py --host {host} --port {port} --client-id client3 "
            f"--data data/client3_data.pt --limit {limit} --threads 1 --device cpu | tee "
            f"{'client3_full.log' if args.full else 'client3.log'}\n"
        )

    print(f"训练配置 · {rounds} 轮 · 每端 {samples_per_client:,} 张 · FP32")
    print(f"原始日志保存在 {output.resolve()}")
    offset = 0
    deadline = time.monotonic() + 115 + 120 * rounds
    try:
        start(
            "server",
            "server.py",
            "--test-data",
            "data/test_data.pt",
            "--rounds",
            str(rounds),
            "--epochs",
            "1",
            "--mode",
            "fp32",
            "--output",
            str(output),
        )
        server = processes["server"]
        while True:
            records, offset = events_since(output / "server.log", offset)
            for row in records:
                event = row["event"]
                if event == "listening":
                    print(f"监听 {host}:{port}")
                    start_mac_clients()
                elif event == "registered":
                    print(
                        f"注册 {row['client_id']} · 地址 {row['address'][0]} · 样本 {row['samples']}"
                    )
                    if row["samples"] != samples_per_client:
                        raise RuntimeError(
                            f"{row['client_id']} 提交了 {row['samples']:,} 张，"
                            f"这次每端要求 {samples_per_client:,} 张。"
                            f"核对训练文件和 --limit {limit} 后重启。"
                        )
                elif event in ("broadcast", "update_received"):
                    print(
                        f"{'下发' if event == 'broadcast' else '回传'} {row['client_id']} · 第 {row['round']} 轮 · 完整帧 {row['wire_bytes']:,} B"
                    )
                elif event == "aggregated":
                    print(
                        f"聚合 {', '.join(row['participants'])} · {row['samples']:,} 张"
                    )
                elif event == "evaluation":
                    print(
                        f"第 {row['round']} 轮 · 测试准确率 {row['accuracy']:.2%} · 累计 {row['elapsed_s']:.2f} 秒"
                    )
                elif event in (
                    "client_failed",
                    "client_timeout",
                    "round_skipped",
                    "registration_rejected",
                ):
                    print(json.dumps(row, ensure_ascii=False))
            if server.poll() is not None:
                if server.returncode:
                    raise RuntimeError("服务器退出，请查看 server.log。")
                # 标准服务器退出前已写入全部记录，之后统一复核。
                break
            if any(
                proc.poll() not in (None, 0)
                for name, proc in processes.items()
                if name != "server"
            ):
                raise RuntimeError(
                    "本机客户端失败，请查看 client1.log 和 client2.log。"
                )
            if time.monotonic() > deadline:
                raise RuntimeError("演示等待超时。")
            time.sleep(0.15)
        verify_training(output, args.host, rounds, samples_per_client)
    except (OSError, ValueError, RuntimeError, StopIteration, KeyboardInterrupt) as exc:
        print(
            f"演示未验收。{exc or '缺少跨设备训练证据'} 日志在 {output.resolve()}。",
            file=sys.stderr,
        )
        return 1
    finally:
        for proc in processes.values():
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    print("正在用最终模型重新推理并生成本次展示页。")
    try:
        publish(output, PROJECT_ROOT, open_browser=not args.no_open)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(
            f"训练已通过验收，展示页生成失败：{exc}。原始记录在 {output.resolve()}。",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
