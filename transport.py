"""有界、无 pickle 的 TCP 消息协议。

线上字节为 ``!Q 包体长度 | !I JSON长度 | UTF-8 JSON | payload``。
包体最长 16 MiB，JSON 最长 1 MiB。JSON envelope 包含 magic="FLTCP"、
version=1、meta（调用方字典）、payload_bytes、payload_sha256。校验长度、
版本和 SHA-256 后才返回消息；SHA-256 仅检测内容损坏，不提供身份认证。
一条连接可以连续发送多帧，读取始终按长度进行，不依赖 TCP 分包边界。

send 的 duration_s 包含固定 latency_ms、按字节节奏等待和 socket.sendall
阻塞时间。bandwidth_mbps 使用十进制 Mbps，0 表示不限制；它对完整线上
帧限速，每个最多 64 KiB 的块在对应累计字节预算就绪后真实写入 socket。
latency_ms 在每条消息发出前只等待一次，模拟单向固定时延。这是应用层
可重复的网络条件模拟，不等同于真实 WAN、内核流量整形或 RTT 测量。

recv 的 wait_s 是等待该帧首字节的时间，receive_s 是首字节之后至完整帧
接收及校验完毕的时间；duration_s 是两者之和。wire_bytes 包含 8 字节
外部长度、4 字节 JSON 长度、JSON 和 payload，payload_bytes 仅指 payload。
EOF 抛出 EOFError，格式/完整性失败抛 ProtocolError，socket.timeout 原样
传播。任何错误之后，调用方必须丢弃连接；本模块不尝试重同步残缺帧。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import struct
import time

MAX_FRAME_BYTES = 16 * 1024 * 1024
MAX_JSON_BYTES = 1024 * 1024
MAGIC = "FLTCP"
VERSION = 1


class ProtocolError(ValueError):
    """报文不符合协议，当前连接不可继续使用。"""


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolError(f"JSON 字段重复：{key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ProtocolError(f"JSON 含非法常量：{value}")


def _check_json_value(value):
    """避免 JSON 将非字符串键或 tuple 静默转换，保持元数据语义。"""
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float) and math.isfinite(value):
        return
    if isinstance(value, list):
        for item in value:
            _check_json_value(item)
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for item in value.values():
            _check_json_value(item)
        return
    raise ProtocolError("meta 必须仅含有限数值和标准 JSON 类型，所有键必须为字符串")


def recv_exact(sock, size: int) -> bytes:
    """循环读取恰好 size 字节；空读为 EOF，超时保持 socket 原异常。"""
    if type(size) is not int or size < 0 or size > MAX_FRAME_BYTES:
        raise ProtocolError("读取长度无效或超出上限")
    pieces = []
    remaining = size
    while remaining:
        piece = sock.recv(min(remaining, 64 * 1024))
        if not piece:
            raise EOFError(f"TCP 流提前结束：还缺 {remaining}/{size} 字节")
        pieces.append(piece)
        remaining -= len(piece)
    return b"".join(pieces)


def send_message(
    sock,
    meta: dict,
    payload: bytes = b"",
    *,
    bandwidth_mbps: float = 0.0,
    latency_ms: float = 0.0,
) -> dict:
    """发送一个完整消息；统计时间从开始处理本条消息起计算。"""
    started = time.perf_counter()
    if not isinstance(meta, dict):
        raise ProtocolError("meta 必须为字典")
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise ProtocolError("payload 必须为字节串")
    if len(payload) > MAX_FRAME_BYTES:
        raise ProtocolError("payload 超出 16 MiB 上限")
    payload = bytes(payload)
    for name, value in (("bandwidth_mbps", bandwidth_mbps), ("latency_ms", latency_ms)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{name} 必须为有限非负数")
    _check_json_value(meta)
    envelope = {
        "magic": MAGIC,
        "version": VERSION,
        "meta": meta,
        "payload_bytes": len(payload),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
    }
    encoded_meta = json.dumps(
        envelope, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    if len(encoded_meta) > MAX_JSON_BYTES:
        raise ProtocolError("JSON 元数据超出上限")
    body_size = 4 + len(encoded_meta) + len(payload)
    if body_size > MAX_FRAME_BYTES:
        raise ProtocolError("完整包体超出 16 MiB 上限")
    frame = struct.pack("!QI", body_size, len(encoded_meta)) + encoded_meta + payload
    if latency_ms:
        time.sleep(latency_ms / 1000.0)
    if bandwidth_mbps:
        bytes_per_second = bandwidth_mbps * 1_000_000 / 8
        chunk_size = min(64 * 1024, max(1, int(bytes_per_second * 0.01)))
        pace_started = time.perf_counter()
        for offset in range(0, len(frame), chunk_size):
            end = min(offset + chunk_size, len(frame))
            delay = (end / bytes_per_second) - (time.perf_counter() - pace_started)
            if delay > 0:
                time.sleep(delay)
            sock.sendall(frame[offset:end])
    else:
        sock.sendall(frame)
    return {
        "wire_bytes": len(frame),
        "payload_bytes": len(payload),
        "duration_s": time.perf_counter() - started,
    }


def recv_message(sock):
    """读取一帧，返回 ``(meta, payload, stats)``，失败时不返回半条消息。"""
    started = time.perf_counter()
    first = recv_exact(sock, 1)
    first_at = time.perf_counter()
    body_size = struct.unpack("!Q", first + recv_exact(sock, 7))[0]
    if body_size < 4 or body_size > MAX_FRAME_BYTES:
        raise ProtocolError("包体长度无效或超出 16 MiB 上限")
    json_size = struct.unpack("!I", recv_exact(sock, 4))[0]
    if json_size == 0 or json_size > MAX_JSON_BYTES or json_size > body_size - 4:
        raise ProtocolError("JSON 长度无效或超出包体")
    raw_json = recv_exact(sock, json_size)
    try:
        envelope = json.loads(
            raw_json.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ProtocolError("无法解析 UTF-8 JSON 元数据") from exc
    expected_fields = {"magic", "version", "meta", "payload_bytes", "payload_sha256"}
    if not isinstance(envelope, dict) or set(envelope) != expected_fields:
        raise ProtocolError("envelope 字段不符合协议")
    if (
        envelope["magic"] != MAGIC
        or type(envelope["version"]) is not int
        or envelope["version"] != VERSION
    ):
        raise ProtocolError("魔数或版本不匹配")
    if not isinstance(envelope["meta"], dict):
        raise ProtocolError("meta 不是字典")
    _check_json_value(envelope["meta"])
    payload_size = body_size - 4 - json_size
    if (
        type(envelope["payload_bytes"]) is not int
        or envelope["payload_bytes"] != payload_size
    ):
        raise ProtocolError("payload 长度与元数据不匹配")
    expected_hash = envelope["payload_sha256"]
    if (
        not isinstance(expected_hash, str)
        or len(expected_hash) != 64
        or any(c not in "0123456789abcdef" for c in expected_hash)
    ):
        raise ProtocolError("SHA-256 字段无效")
    payload = recv_exact(sock, payload_size)
    if not hmac.compare_digest(hashlib.sha256(payload).hexdigest(), expected_hash):
        raise ProtocolError("payload SHA-256 校验失败")
    ended = time.perf_counter()
    return (
        envelope["meta"],
        payload,
        {
            "wire_bytes": 8 + body_size,
            "payload_bytes": payload_size,
            "duration_s": ended - started,
            "wait_s": first_at - started,
            "receive_s": ended - first_at,
        },
    )
