"""中心服务器与边缘服务器复用的并发聚合器。超时连接关闭，不复用残缺字节流。"""

import concurrent.futures as cf
import socket
import time

from codec import encode_state, decode_delta
from transport import send_message, recv_message
from common import log, state_hash, weighted_average


def connect(host, port, timeout=60):
    deadline = time.monotonic() + timeout
    while True:
        try:
            sock = socket.create_connection((host, port), timeout=min(5, timeout))
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(120)
            return sock
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.1)


def close_socket(sock):
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    sock.close()


def register(sock, client_id, samples):
    send_message(sock, {"type": "hello", "client_id": client_id, "samples": samples})
    welcome, body, _ = recv_message(sock)
    if (
        body
        or welcome.get("type") != "welcome"
        or welcome.get("client_id") != client_id
    ):
        raise ValueError("未收到本节点的注册确认")


def check_round(meta, kind, number):
    # JSON 中的 true、1.0 和 1 必须分开判定。
    if (
        meta.get("type") != kind
        or type(meta.get("round")) is not int
        or meta["round"] != number
    ):
        raise ValueError(f"期望第 {number} 轮的 {kind} 消息")


def receive_ack(sock, number):
    ack, body, _ = recv_message(sock)
    check_round(ack, "ack", number)
    if body or type(ack.get("accepted")) is not bool:
        raise ValueError("ACK 格式错误")
    return ack["accepted"]


class Federation:
    def __init__(self, host, port, expected, role="server", connect_timeout=90):
        self.role = role
        self.peers = {}
        self.expected = set(expected)
        self.pool = cf.ThreadPoolExecutor(max_workers=len(expected))
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((host, port))
        listener.listen(len(expected) + 4)
        self.listener = listener
        log("listening", role=role, host=host, port=listener.getsockname()[1])
        deadline = time.monotonic() + connect_timeout
        try:
            while set(self.peers) != self.expected:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("等待节点注册超时")
                listener.settimeout(remaining)
                sock, address = listener.accept()
                try:
                    sock.settimeout(min(10, max(0.001, deadline - time.monotonic())))
                    meta, body, _ = recv_message(sock)
                    cid, n = meta.get("client_id"), meta.get("samples")
                    if (
                        meta.get("type") != "hello"
                        or body
                        or not isinstance(cid, str)
                        or cid not in self.expected
                        or cid in self.peers
                    ):
                        raise ValueError("非法或重复注册")
                    if (
                        not isinstance(n, int)
                        or isinstance(n, bool)
                        or not 0 < n <= 60000
                    ):
                        raise ValueError("非法样本数")
                    send_message(sock, {"type": "welcome", "client_id": cid})
                    self.peers[cid] = {"socket": sock, "samples": n}
                    log(
                        "registered",
                        role=role,
                        client_id=cid,
                        samples=n,
                        address=address,
                    )
                except (ValueError, OSError, EOFError) as exc:
                    close_socket(sock)
                    log("registration_rejected", reason=str(exc))
        except BaseException:
            self.close()
            raise
        finally:
            listener.close()

    @property
    def samples(self):
        return sum(p["samples"] for p in self.peers.values())

    def _exchange(
        self,
        cid,
        peer,
        state,
        payload,
        command,
        deadline,
        bandwidth_mbps,
        latency_ms,
        traffic,
    ):
        sock = peer["socket"]

        def remaining():
            sock.settimeout(max(0.001, deadline - time.monotonic()))

        remaining()
        sent = send_message(
            sock, command, payload, bandwidth_mbps=bandwidth_mbps, latency_ms=latency_ms
        )
        traffic["send"][cid] = sent
        log("broadcast", role=self.role, round=command["round"], client_id=cid, **sent)
        remaining()
        meta, body, received = recv_message(sock)
        traffic["receive"][cid] = received
        if time.monotonic() > deadline:
            raise TimeoutError("整轮截止时间已到")
        check_round(meta, "update", command["round"])
        if (
            meta.get("base_hash") != command["base_hash"]
            or meta.get("client_id") != cid
        ):
            raise ValueError("拒绝错基模型或身份不一致的更新")
        n = meta.get("samples")
        if (
            not isinstance(n, int)
            or isinstance(n, bool)
            or not 0 < n <= peer["samples"]
        ):
            raise ValueError("更新样本数不合法")
        mode = meta.get("codec")
        if mode != command["upload_codec"]:
            raise ValueError("上传编码与本轮要求不一致")
        decode_start = time.perf_counter()
        updated = decode_delta(body, state, mode=mode)
        received["decode_s"] = time.perf_counter() - decode_start
        log(
            "update_received",
            role=self.role,
            round=command["round"],
            client_id=cid,
            codec=mode,
            **received,
        )
        return {
            "id": cid,
            "state": updated,
            "samples": n,
            "send": sent,
            "receive": received,
            "client_metrics": meta.get("metrics", {}),
            "codec": mode,
        }

    def round(
        self,
        state,
        number,
        *,
        epochs=1,
        batch_size=128,
        lr=0.01,
        seed=42,
        timeout=120,
        min_clients=None,
        bandwidth_mbps=0.0,
        latency_ms=0.0,
        mode="fp32",
        error_feedback=False,
        round_offset=0,
    ):
        if type(number) is not int or number < 1:
            raise ValueError("轮次必须是正整数")
        if mode not in ("fp32", "gzip", "int8"):
            raise ValueError("未知上传编码")
        if min_clients is not None and (
            not isinstance(min_clients, int)
            or isinstance(min_clients, bool)
            or not 1 <= min_clients <= len(self.expected)
        ):
            raise ValueError("min_clients 必须为1到预期节点数之间的整数")
        if not self.peers:
            stats = {
                "round": number,
                "participants": [],
                "dropped": [],
                "samples": 0,
                "round_s": 0.0,
                "upload_wire_bytes": 0,
                "download_wire_bytes": 0,
                "ack_wire_bytes": 0,
                "nodes": [],
                "skipped": True,
                "reason": "没有在线客户端，保留原模型",
            }
            log("round_skipped", role=self.role, **stats)
            return state, stats
        min_clients = len(self.expected) if min_clients is None else min_clients
        started = time.perf_counter()
        deadline = time.monotonic() + timeout
        payload, encoding = encode_state(state, mode="fp32")
        command = {
            "type": "train",
            "round": number,
            "base_hash": state_hash(state),
            "codec": "fp32",
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "seed": seed,
            "upload_codec": mode,
            "error_feedback": error_feedback,
            "round_offset": round_offset,
        }
        traffic = {"send": {}, "receive": {}}
        futures = {
            self.pool.submit(
                self._exchange,
                cid,
                p,
                state,
                payload,
                command,
                deadline,
                bandwidth_mbps,
                latency_ms,
                traffic,
            ): cid
            for cid, p in self.peers.items()
        }
        done, pending = cf.wait(futures, timeout=max(0, deadline - time.monotonic()))
        accepted = []
        dropped = []
        for future in done:
            cid = futures[future]
            try:
                accepted.append(future.result())
            except Exception as exc:
                dropped.append(cid)
                log("client_failed", round=number, client_id=cid, reason=str(exc))
        for future in pending:
            cid = futures[future]
            dropped.append(cid)
            log("client_timeout", round=number, client_id=cid, deadline_s=timeout)
        for cid in dropped:
            close_socket(self.peers.pop(cid)["socket"])
        accepted.sort(key=lambda x: x["id"])
        if not accepted or len(accepted) < min_clients:
            ack_wire = 0
            for row in accepted:
                try:
                    ack = send_message(
                        self.peers[row["id"]]["socket"],
                        {"type": "ack", "round": number, "accepted": False},
                    )
                    ack_wire += ack["wire_bytes"]
                except OSError:
                    close_socket(self.peers.pop(row["id"])["socket"])
            stats = {
                "round": number,
                "participants": [],
                "dropped": dropped,
                "samples": 0,
                "round_s": time.perf_counter() - started,
                "skipped": True,
                "reason": f"有效更新 {len(accepted)} 少于 quorum {min_clients}，保留原模型",
                "upload_wire_bytes": sum(
                    r["wire_bytes"] for r in list(traffic["receive"].values())
                ),
                "download_wire_bytes": sum(
                    r["wire_bytes"] for r in list(traffic["send"].values())
                ),
                "ack_wire_bytes": ack_wire,
                "nodes": [],
            }
            log("round_skipped", role=self.role, **stats)
            return state, stats
        result = weighted_average([(r["state"], r["samples"]) for r in accepted])
        # ACK 在聚合成功后发送；客户端只有在此时才提交误差反馈残差。
        ack_wire = 0
        for row in accepted:
            try:
                ack = send_message(
                    self.peers[row["id"]]["socket"],
                    {"type": "ack", "round": number, "accepted": True},
                )
                ack_wire += ack["wire_bytes"]
            except OSError:
                close_socket(self.peers.pop(row["id"])["socket"])
        stats = {
            "round": number,
            "participants": [r["id"] for r in accepted],
            "dropped": dropped,
            "samples": sum(r["samples"] for r in accepted),
            "round_s": time.perf_counter() - started,
            "upload_wire_bytes": sum(
                r["wire_bytes"] for r in list(traffic["receive"].values())
            ),
            "download_wire_bytes": sum(
                r["wire_bytes"] for r in list(traffic["send"].values())
            ),
            "ack_wire_bytes": ack_wire,
            "encoding": encoding,
            "nodes": [{k: v for k, v in r.items() if k != "state"} for r in accepted],
        }
        # 统计所有完成的帧（包括被拒绝的完整帧）；残缺帧与TCP/IP重传不在应用层统计口径内。
        log(
            "aggregated",
            role=self.role,
            **{k: v for k, v in stats.items() if k not in ("nodes", "encoding")},
        )
        return result, stats

    def close(self):
        for p in self.peers.values():
            try:
                send_message(p["socket"], {"type": "stop"})
            except OSError:
                pass
            close_socket(p["socket"])
        self.peers.clear()
        self.listener.close()
        self.pool.shutdown(wait=True, cancel_futures=True)
