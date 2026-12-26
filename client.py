"""客户端：只读取自己的 shard，参数交换完全通过 TCP。"""

import argparse
import socket
import time

import torch

from model import build_model
from common import setup, client_dataset, cpu_state, train, log, state_hash
from codec import decode_state, compress_delta
from federation import connect, close_socket, register, check_round, receive_ack
from transport import send_message, recv_message


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--client-id", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.add_argument("--bandwidth-mbps", type=float, default=0.0)
    p.add_argument("--latency-ms", type=float, default=0.0)
    p.add_argument("--delay-seconds", type=float, default=0.0)
    p.add_argument("--delay-round", type=int, default=1)
    p.add_argument(
        "--prepare-optimizer", action="store_true", help="注册前加载 SGD 的延迟依赖"
    )
    return p


def main():
    args = parser().parse_args()
    setup(42, args.threads)
    data = client_dataset(args.data, args.client_id, args.limit)
    if args.prepare_optimizer:
        # 掉队实验只有 3 秒。在注册之前完成首次构造的延迟导入，不读样本、不做梯度更新。
        started = time.perf_counter()
        torch.optim.SGD(build_model().parameters(), lr=0.01)
        log(
            "optimizer_ready",
            client_id=args.client_id,
            elapsed_s=time.perf_counter() - started,
        )
    sock = connect(args.host, args.port)
    try:
        register(sock, args.client_id, len(data))
        residual = None
        template = cpu_state(build_model())
        r = 1
        while True:
            cmd, body, received = recv_message(sock)
            if cmd.get("type") == "stop":
                break
            check_round(cmd, "train", r)
            decode_start = time.perf_counter()
            base = decode_state(body, mode=cmd["codec"], template=template)
            decode_s = time.perf_counter() - decode_start
            if state_hash(base) != cmd["base_hash"]:
                raise ValueError("基模型摘要不符")
            log("model_received", client_id=args.client_id, round=r, **received)
            if r == args.delay_round and args.delay_seconds:
                log(
                    "delay_injected",
                    client_id=args.client_id,
                    round=r,
                    seconds=args.delay_seconds,
                )
                time.sleep(args.delay_seconds)
            cid_num = int("".join(c for c in args.client_id if c.isdigit()))
            local, metrics = train(
                base,
                data,
                epochs=cmd["epochs"],
                batch_size=cmd["batch_size"],
                lr=cmd["lr"],
                seed=cmd["seed"] + r * 100 + cid_num,
                device=args.device,
            )
            mode = cmd["upload_codec"]
            ef = cmd.get("error_feedback", False)
            payload, encoding, candidate = compress_delta(
                local, base, mode=mode, residual=residual if ef else None
            )
            metrics.update(encoding)
            metrics["download_decode_s"] = decode_s
            sent = send_message(
                sock,
                {
                    "type": "update",
                    "client_id": args.client_id,
                    "round": r,
                    "base_hash": cmd["base_hash"],
                    "samples": len(data),
                    "codec": mode,
                    "metrics": metrics,
                },
                payload,
                bandwidth_mbps=args.bandwidth_mbps,
                latency_ms=args.latency_ms,
            )
            log(
                "update_sent",
                client_id=args.client_id,
                round=r,
                codec=mode,
                metrics=metrics,
                **sent,
            )
            accepted = receive_ack(sock, r)
            if accepted and ef:
                residual = candidate
            log("update_ack", client_id=args.client_id, round=r, accepted=accepted)
            r += 1
    except (BrokenPipeError, ConnectionResetError, EOFError, socket.timeout) as exc:
        log(
            "disconnected",
            client_id=args.client_id,
            reason=str(exc),
            residual_committed=False,
        )
    finally:
        close_socket(sock)


if __name__ == "__main__":
    main()
