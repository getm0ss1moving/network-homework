"""启动独立 TCP 进程，保存各节点原始日志，实时展示训练进度。"""

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent
CONSOLE = Lock()


def free_ports(count):
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(count)]
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in sockets]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--topology", choices=["central", "hierarchical", "ring"], default="central"
    )
    p.add_argument("--mode", choices=["fp32", "gzip", "int8"], default="fp32")
    p.add_argument("--error-feedback", action="store_true")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--epochs", type=int, choices=[1, 2], default=1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--limit", type=int, help="每端样本上限，0 使用全部数据")
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.add_argument("--bandwidth-mbps", type=float, default=0.0)
    p.add_argument("--latency-ms", type=float, default=0.0)
    p.add_argument("--timeout", type=float)
    p.add_argument("--min-clients", type=int)
    p.add_argument(
        "--straggler",
        action="store_true",
        help="首轮 client3 延迟 5 秒，默认超时 3 秒，最少 2 端，每端 2000 条",
    )
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument(
        "--output", type=Path, help="新建实验目录，已有路径会报错。默认保存在 runs/ 下"
    )
    a = p.parse_args(argv)
    if a.straggler and a.topology != "central":
        p.error("--straggler 仅适用于 central")
    if a.topology == "ring" and (
        a.mode != "fp32"
        or a.bandwidth_mbps
        or a.latency_ms
        or a.min_clients is not None
        or a.timeout is not None
    ):
        p.error("ring 仅支持无节流 FP32，不能设置聚合门槛和轮次超时")
    if a.error_feedback and a.mode != "int8":
        p.error("--error-feedback 只适用于 --mode int8")
    if a.timeout is None:
        a.timeout = 3 if a.straggler else 120
    if a.limit is None:
        a.limit = 2000 if a.straggler else 0
    if a.min_clients is None and a.straggler:
        a.min_clients = 2
    expected = 2 if a.topology == "hierarchical" else 3
    if a.min_clients is not None and not 1 <= a.min_clients <= expected:
        p.error(f"--min-clients 须在 1 和 {expected} 之间")
    if (
        min(a.rounds, a.batch_size, a.threads) < 1
        or a.limit < 0
        or not 0 <= a.seed < 2**32
    ):
        p.error("轮数、批量和线程数须为正，样本上限非负，种子须为 32 位无符号整数")
    if not all(
        math.isfinite(v) for v in (a.lr, a.timeout, a.bandwidth_mbps, a.latency_ms)
    ):
        p.error("参数须为有限数")
    if min(a.lr, a.timeout) <= 0 or min(a.bandwidth_mbps, a.latency_ms) < 0:
        p.error("学习率和超时须为正，带宽和时延非负")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    a.output = (a.output or ROOT / "runs" / f"{stamp}_{a.topology}").resolve()
    a.data_dir = a.data_dir.resolve()
    if a.output.exists():
        p.error(f"输出路径已存在，请指定新目录 {a.output}")
    return a


def event_text(row):
    event = row["event"]
    peer = row.get("client_id", "")
    prefix = f"第 {row['round']} 轮 " if "round" in row else ""
    if event in ("broadcast", "update_received", "ring_sent", "ring_received"):
        if event == "ring_sent":
            peer = f"node{row['node']} → node{row['to']}"
        elif event == "ring_received":
            peer = f"node{row['node']}"
        size = f"{peer} payload={row['payload_bytes']} B wire={row['wire_bytes']} B"
        if event in ("broadcast", "ring_sent"):
            return prefix + f"SEND {size} send={row['duration_s']:.6f}s"
        return (
            prefix
            + f"RECV {size} wait={row['wait_s']:.4f}s receive={row['receive_s']:.6f}s"
        )
    if event == "aggregated":
        return (
            prefix
            + f"聚合 {','.join(row['participants'])} 样本={row['samples']} 用时={row['round_s']:.3f}s"
        )
    if event == "evaluation":
        return (
            prefix
            + f"测试准确率={row['accuracy']:.2%} 累计耗时={row['elapsed_s']:.3f}s"
        )
    if event == "delay_injected":
        return prefix + f"{peer} 注入延迟 {row['seconds']}s"
    if event in ("client_failed", "client_timeout", "disconnected", "round_skipped"):
        reason = row.get("reason", "超时")
        return prefix + f"{peer} {event} {reason}"


def stream_log(name, pipe, path):
    with pipe, path.open("x", encoding="utf-8", buffering=1) as log:
        for line in pipe:
            log.write(line)
            try:
                msg = event_text(json.loads(line))
            except (ValueError, KeyError, TypeError):
                msg = line.rstrip()
            if msg:
                with CONSOLE:
                    print(f"[{name}] {msg}", flush=True)


def wait_for_nodes(children, readers, deadline):
    while True:
        for reader in readers:
            if reader.done():
                reader.result()
        status = {name: proc.poll() for name, proc, _ in children}
        failed = {k: v for k, v in status.items() if v not in (None, 0)}
        if failed:
            raise RuntimeError(f"节点异常退出 {failed}，请检查对应日志")
        if None not in status.values():
            return
        if time.monotonic() > deadline:
            raise TimeoutError("实验总时限到达")
        time.sleep(0.1)


def evaluate_ring(args, config):
    # 所有节点退出后离线评估，启动器不参与训练和模型传递。
    import torch
    from common import setup, load_dataset, evaluate, write_json, state_hash

    setup(args.seed, args.threads)
    test = load_dataset(args.data_dir / "test_data.pt")
    output = args.output
    rows = json.loads((output / "ring_timing.json").read_text())
    if len(rows) != args.rounds:
        raise RuntimeError("环形训练轮次不完整")
    for row in rows:
        state = torch.load(output / f"round_{row['round']}.pt", weights_only=True)
        row.update(evaluate(state, test))
        print("[ring 离线评估]", event_text(dict(row, event="evaluation")), flush=True)
    torch.save(state, output / "final_model.pt")
    write_json(output / "metrics.json", {"config": config, "rounds": rows})
    write_json(
        output / "summary.json",
        {
            "final_accuracy": rows[-1]["accuracy"],
            "rounds": len(rows),
            "elapsed_s": rows[-1]["elapsed_s"],
            "model_sha256": state_hash(state),
            "test_samples": len(test),
        },
    )


def main():
    args = parse_args()
    output, data = args.output, args.data_dir
    for name in ("client1", "client2", "client3", "test"):
        if not (data / f"{name}_data.pt").is_file():
            raise SystemExit(
                f"缺少 {data}/{name}_data.pt，请先执行 python fetch_data.py"
            )
    output.mkdir(parents=True, exist_ok=False)
    print(f"实验目录 {output}", flush=True)
    hierarchical = args.topology == "hierarchical"
    local = data
    if hierarchical:
        local = output / "six_clients"
        subprocess.run(
            [
                sys.executable,
                ROOT / "prepare_data.py",
                "--source",
                data,
                "--output",
                local,
            ],
            check=True,
        )
    ports = free_ports(3)
    children, readers = [], []
    pool = ThreadPoolExecutor(max_workers=9)

    def spawn(name, script, argv):
        path = output / f"{name}.log"
        command = [sys.executable, "-u", str(ROOT / script), *map(str, argv)]
        proc = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            env={**os.environ, "OMP_NUM_THREADS": str(args.threads)},
        )
        children.append((name, proc, command))
        readers.append(pool.submit(stream_log, name, proc.stdout, path))
        print(f"启动 {name} PID={proc.pid} 日志={path}", flush=True)

    hyper = [
        "--rounds",
        args.rounds,
        "--epochs",
        args.epochs,
        "--batch-size",
        args.batch_size,
        "--lr",
        args.lr,
        "--seed",
        args.seed,
        "--threads",
        args.threads,
    ]
    net = ["--bandwidth-mbps", args.bandwidth_mbps, "--latency-ms", args.latency_ms]
    try:
        if args.topology == "ring":
            for i in range(1, 4):
                spawn(
                    f"client{i}",
                    "ring.py",
                    [
                        "--node",
                        i,
                        "--port",
                        ports[i - 1],
                        "--next-port",
                        ports[i % 3],
                        "--data",
                        data / f"client{i}_data.pt",
                        "--output",
                        output,
                        *hyper,
                        "--limit",
                        args.limit,
                        "--device",
                        args.device,
                    ],
                )
        else:
            ids = "edge1,edge2" if hierarchical else "client1,client2,client3"
            server_args = [
                "--port",
                ports[0],
                "--clients",
                ids,
                "--test-data",
                data / "test_data.pt",
                "--output",
                output,
                *hyper,
                *net,
                "--mode",
                args.mode,
                "--timeout",
                args.timeout,
            ]
            if args.error_feedback:
                server_args += ["--error-feedback"]
            if args.min_clients is not None:
                server_args += ["--min-clients", args.min_clients]
            spawn("server", "server.py", server_args)
            if hierarchical:
                for e in (1, 2):
                    ids = ",".join(f"client{i}" for i in range(3 * e - 2, 3 * e + 1))
                    spawn(
                        f"edge{e}",
                        "edge.py",
                        [
                            "--edge-id",
                            f"edge{e}",
                            "--port",
                            ports[e],
                            "--cloud-port",
                            ports[0],
                            "--clients",
                            ids,
                            *net,
                        ],
                    )
            for i in range(1, 7 if hierarchical else 4):
                port = ports[(i - 1) // 3 + 1] if hierarchical else ports[0]
                argv = [
                    "--port",
                    port,
                    "--client-id",
                    f"client{i}",
                    "--data",
                    local / f"client{i}_data.pt",
                    "--limit",
                    args.limit,
                    "--threads",
                    args.threads,
                    "--device",
                    args.device,
                    *net,
                ]
                if args.straggler:
                    argv += ["--prepare-optimizer"]
                    if i == 3:
                        argv += ["--delay-seconds", 5, "--delay-round", 1]
                spawn(f"client{i}", "client.py", argv)
        config = {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        }
        record = {
            "python": sys.executable,
            "config": config,
            "ports": ports,
            "processes": [
                {"name": n, "pid": p.pid, "command": c} for n, p, c in children
            ],
        }
        (output / "launch.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf8"
        )
        wait_for_nodes(
            children,
            readers,
            time.monotonic() + max(600, args.rounds * args.timeout * 2),
        )
    finally:
        for _, proc, _ in children:
            if proc.poll() is None:
                proc.terminate()
        for _, proc, _ in children:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        pool.shutdown(wait=True)
    for reader in readers:
        reader.result()
    if args.topology == "ring":
        evaluate_ring(args, config)
    rows = json.loads((output / "metrics.json").read_text())["rounds"]
    if len(rows) != args.rounds or all(row.get("skipped") for row in rows):
        raise RuntimeError("实验未完成预定轮数或所有轮次均被跳过，请检查日志")
    print((output / "summary.json").read_text(encoding="utf8"), flush=True)


if __name__ == "__main__":
    main()
