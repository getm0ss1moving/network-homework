"""中心或云服务器：等待注册、并发广播/收集、加权聚合、独立测试。"""

import argparse
import time
from pathlib import Path
import torch
from model import build_model
from common import setup, cpu_state, load_dataset, evaluate, write_json, log, state_hash
from federation import Federation


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--clients", default="client1,client2,client3")
    p.add_argument("--test-data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--epochs", type=int, choices=[1, 2], default=1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--min-clients", type=int)
    p.add_argument("--mode", choices=["fp32", "gzip", "int8"], default="fp32")
    p.add_argument("--error-feedback", action="store_true")
    p.add_argument("--bandwidth-mbps", type=float, default=0.0)
    p.add_argument("--latency-ms", type=float, default=0.0)
    return p


def main():
    p = parser()
    args = p.parse_args()
    if args.rounds < 1 or args.timeout <= 0:
        p.error("rounds与timeout须为正数")
    if args.min_clients is not None and not 1 <= args.min_clients <= len(
        args.clients.split(",")
    ):
        p.error("min-clients范围错误")
    setup(args.seed, args.threads)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = vars(args)
    write_json(output / "config.json", config)
    test = load_dataset(args.test_data)
    state = cpu_state(build_model())
    rows = []
    initial = evaluate(state, test)
    log("initial_evaluation", **initial)
    federation = Federation(args.host, args.port, args.clients.split(","))
    start = time.perf_counter()
    cumulative = 0
    edge_total = 0
    try:
        for r in range(1, args.rounds + 1):
            state, stats = federation.round(
                state,
                r,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                timeout=args.timeout,
                min_clients=args.min_clients,
                bandwidth_mbps=args.bandwidth_mbps,
                latency_ms=args.latency_ms,
                mode=args.mode,
                error_feedback=args.error_feedback,
            )
            evaluation = evaluate(state, test)
            stats.update(evaluation)
            cumulative += (
                stats["upload_wire_bytes"]
                + stats["download_wire_bytes"]
                + stats["ack_wire_bytes"]
            )
            # 保留本层计数，另记云端与各边缘两层的完整通信量。
            edge_total += sum(
                n["client_metrics"].get(k, 0)
                for n in stats["nodes"]
                if n["id"] in ("edge1", "edge2")
                for k in ("upload_wire_bytes", "download_wire_bytes", "ack_wire_bytes")
            )
            stats.update(
                network_wire_bytes=cumulative + edge_total,
                elapsed_s=time.perf_counter() - start,
                cumulative_wire_bytes=cumulative,
                model_hash=state_hash(state),
            )
            rows.append(stats)
            write_json(
                output / "metrics.json",
                {"config": config, "initial": initial, "rounds": rows},
            )
            log(
                "evaluation",
                round=r,
                accuracy=stats["accuracy"],
                loss=stats["loss"],
                elapsed_s=stats["elapsed_s"],
                cumulative_wire_bytes=cumulative,
                test_samples=len(test),
            )
        torch.save(state, output / "final_model.pt")
        write_json(
            output / "summary.json",
            {
                "final_accuracy": rows[-1]["accuracy"],
                "rounds": len(rows),
                "elapsed_s": rows[-1]["elapsed_s"],
                "cumulative_wire_bytes": cumulative,
                "network_wire_bytes": cumulative + edge_total,
                "first_target_round": next(
                    (r["round"] for r in rows if r["accuracy"] > 0.85), None
                ),
                "model_sha256": state_hash(state),
                "test_samples": len(test),
                "config": config,
            },
        )
    finally:
        federation.close()


if __name__ == "__main__":
    main()
