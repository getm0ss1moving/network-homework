"""边缘聚合器：向下聚合三端，向上传本边缘增量；不加载训练或测试数据。"""

import argparse
from model import build_model
from common import setup, cpu_state, state_hash, log
from codec import decode_state, compress_delta
from federation import (
    Federation,
    connect,
    close_socket,
    register,
    check_round,
    receive_ack,
)
from transport import send_message, recv_message


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--edge-id", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--cloud-host", default="127.0.0.1")
    p.add_argument("--cloud-port", type=int, default=9000)
    p.add_argument("--clients", required=True)
    p.add_argument("--bandwidth-mbps", type=float, default=0.0)
    p.add_argument("--latency-ms", type=float, default=0.0)
    args = p.parse_args()
    setup()
    local = Federation(args.host, args.port, args.clients.split(","), role=args.edge_id)
    sock = connect(args.cloud_host, args.cloud_port)
    residual = None
    template = cpu_state(build_model())
    try:
        register(sock, args.edge_id, local.samples)
        r = 1
        while True:
            cmd, body, _ = recv_message(sock)
            if cmd.get("type") == "stop":
                break
            check_round(cmd, "train", r)
            base = decode_state(body, mode=cmd["codec"], template=template)
            if state_hash(base) != cmd["base_hash"]:
                raise ValueError("基模型不符")
            state, metrics = local.round(
                base,
                r,
                epochs=cmd["epochs"],
                batch_size=cmd["batch_size"],
                lr=cmd["lr"],
                seed=cmd["seed"],
                mode=cmd["upload_codec"],
                error_feedback=cmd["error_feedback"],
                bandwidth_mbps=args.bandwidth_mbps,
                latency_ms=args.latency_ms,
            )
            mode = cmd["upload_codec"]
            ef = cmd["error_feedback"]
            payload, enc, candidate = compress_delta(
                state, base, mode=mode, residual=residual if ef else None
            )
            # cloud日志保留边缘层总流量，可与云端流量相加得到层级全网成功帧字节数。
            metrics.update(enc)
            send_message(
                sock,
                {
                    "type": "update",
                    "round": r,
                    "base_hash": cmd["base_hash"],
                    "client_id": args.edge_id,
                    "samples": metrics["samples"],
                    "codec": mode,
                    "metrics": metrics,
                },
                payload,
                bandwidth_mbps=args.bandwidth_mbps,
                latency_ms=args.latency_ms,
            )
            accepted = receive_ack(sock, r)
            if accepted and ef:
                residual = candidate
            log("edge_ack", edge_id=args.edge_id, round=r, accepted=accepted)
            r += 1
    finally:
        local.close()
        close_socket(sock)


if __name__ == "__main__":
    main()
