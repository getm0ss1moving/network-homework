"""三个对等节点组成单向环。训练模型仅经TCP依次1→2→3→1传递，无中心聚合器。"""

import argparse
import socket
import time
from pathlib import Path
import torch
from common import setup, client_dataset, cpu_state, train, log, write_json
from model import build_model
from codec import encode_state, decode_state
from federation import connect, close_socket, check_round
from transport import send_message, recv_message


def receive_model(incoming, node, r, template):
    meta, body, received = recv_message(incoming)
    check_round(meta, "ring_model", r)
    if type(meta.get("from")) is not int or meta["from"] != (node - 2) % 3 + 1:
        raise ValueError("环形发送节点不符")
    state = decode_state(body, template=template)
    log("ring_received", round=r, node=node, **received)
    return state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--node", type=int, choices=[1, 2, 3], required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--next-host", default="127.0.0.1")
    p.add_argument("--next-port", type=int, required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--epochs", type=int, choices=[1, 2], default=1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    setup(args.seed, args.threads)
    data = client_dataset(args.data, f"client{args.node}", args.limit)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((args.host, args.port))
    listener.listen(1)
    listener.settimeout(90)
    log("ring_listening", node=args.node, port=args.port, next_port=args.next_port)
    outgoing = connect(args.next_host, args.next_port)
    incoming, _ = listener.accept()
    incoming.settimeout(300)
    listener.close()
    state = cpu_state(build_model())
    template = state
    rows = []
    started = time.perf_counter()
    try:
        for r in range(1, args.rounds + 1):
            if args.node != 1:
                state = receive_model(incoming, args.node, r, template)
            state, metrics = train(
                state,
                data,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed + r * 100 + args.node,
                device=args.device,
            )
            body, encoding = encode_state(state)
            sent = send_message(
                outgoing, {"type": "ring_model", "round": r, "from": args.node}, body
            )
            log(
                "ring_sent",
                round=r,
                node=args.node,
                to=args.node % 3 + 1,
                metrics=metrics,
                **sent,
            )
            if args.node == 1:
                state = receive_model(incoming, args.node, r, template)
                # 只输出实验产物。任何训练节点均不读取这些文件。
                torch.save(state, output / f"round_{r}.pt")
                rows.append({"round": r, "elapsed_s": time.perf_counter() - started})
                write_json(output / "ring_timing.json", rows)
                log("ring_cycle_complete", round=r, elapsed_s=rows[-1]["elapsed_s"])
    finally:
        close_socket(incoming)
        close_socket(outgoing)


if __name__ == "__main__":
    main()
