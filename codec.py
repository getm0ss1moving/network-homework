"""联邦学习状态与增量的有界张量编码，不使用 pickle/torch.load。

fp32/int8 包体为 ``!I JSON长度 | UTF-8 JSON描述 | 连续小端 tensor字节``；
gzip 使用确定性 gzip 压缩同一 fp32 结构。编码与解压后的完整包体都不能
超过 16 MiB，JSON 上限 1 MiB。描述记录键、shape、原 dtype、存储 dtype、
offset、nbytes，以及 int8 浮点量化的 scale。浮点先转 CPU float32；int8
逐张量使用 max(abs(x))/127 对称量化，零张量 scale=0。整数与布尔保持精确。
解码恢复原 dtype；提供 template 时严格验证键、shape 和原 dtype。

info.raw_bytes 是浮点规范化为 fp32 后、尚未压缩的 tensor数据总字节数，
不包含 JSON；encoded_bytes 是实际 payload 字节数，包含描述；encode_s
包含验证、CPU转换、编码和压缩时间。relative_error 为浮点元素整体 L2
误差比。空/全零张量的误差比定义为 0。

compress_delta 对浮点编码 local-base+residual，对整数/布尔保存 local
完整值。residual 仅含所有浮点键、值为 float32 压缩残差；None 表示本次
不加入反馈。返回 new_residual 而不修改传入对象或任何全局状态。调用方
必须在服务器 ACK 的 accepted=True 后才提交新残差；拒绝或断线时保留
旧残差。decode_delta 重构浮点 base+delta 并恢复 base dtype，替换整数值。
"""

from __future__ import annotations

import gzip
import json
import math
import struct
import time
import zlib

import numpy as np
import torch

MAX_PAYLOAD_BYTES = 16 * 1024 * 1024
MAX_JSON_BYTES = 1024 * 1024
_MODES = {"fp32", "gzip", "int8"}
_DTYPES = {
    "float16": (torch.float16, "<f4"),
    "bfloat16": (torch.bfloat16, "<f4"),
    "float32": (torch.float32, "<f4"),
    "float64": (torch.float64, "<f4"),
    "int8": (torch.int8, "|i1"),
    "int16": (torch.int16, "<i2"),
    "int32": (torch.int32, "<i4"),
    "int64": (torch.int64, "<i8"),
    "uint8": (torch.uint8, "|u1"),
    "bool": (torch.bool, "|b1"),
}
_FLOAT_NAMES = {"float16", "bfloat16", "float32", "float64"}


class CodecError(ValueError):
    """张量编码无效、超限或与模型模板不兼容。"""


def _mode(mode):
    if not isinstance(mode, str) or mode not in _MODES:
        raise CodecError(f"不支持的编码模式：{mode}")


def _dtype_name(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def _validate_state(state):
    if not isinstance(state, dict) or not all(isinstance(key, str) for key in state):
        raise CodecError("state 必须为字符串键字典")
    total = 0
    for key, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
            raise CodecError(f"{key} 必须为普通稠密 Tensor")
        name = _dtype_name(tensor)
        if name not in _DTYPES:
            raise CodecError(f"{key} 的 dtype 不受支持：{name}")
        if tensor.ndim > 32 or any(n > MAX_PAYLOAD_BYTES for n in tensor.shape):
            raise CodecError(f"{key} 的 shape 超出协议上限")
        total += tensor.numel() * np.dtype(_DTYPES[name][1]).itemsize
        if total > MAX_PAYLOAD_BYTES:
            raise CodecError("未压缩 tensor 数据超出 16 MiB 上限")
        if name in _FLOAT_NAMES and not bool(torch.isfinite(tensor).all().item()):
            raise CodecError(f"{key} 含 NaN 或 Inf")


def _cpu_array(tensor, name):
    cpu = tensor.detach().cpu().contiguous()
    if name in _FLOAT_NAMES:
        cpu = cpu.float()
    array = cpu.numpy().astype(np.dtype(_DTYPES[name][1]), copy=False)
    if name in _FLOAT_NAMES and not np.isfinite(array).all():
        raise CodecError("转为 float32 后溢出")
    return array


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CodecError(f"JSON 字段重复：{key}")
        result[key] = value
    return result


def _bad_constant(value):
    raise CodecError(f"JSON 常量无效：{value}")


def encode_state(state: dict, mode: str = "fp32"):
    """编码模型状态，返回 ``(payload, info)``，不会修改输入 tensor。"""
    started = time.perf_counter()
    _mode(mode)
    _validate_state(state)
    descriptors, chunks = [], []
    raw_bytes = offset = 0
    norm_sq = error_sq = 0.0
    for key, tensor in state.items():
        name = _dtype_name(tensor)
        array = _cpu_array(tensor, name)
        raw_bytes += array.nbytes
        entry = {
            "key": key,
            "shape": list(array.shape),
            "dtype": name,
            "storage": _DTYPES[name][1],
            "offset": offset,
        }
        if name in _FLOAT_NAMES:
            reference = array.astype(np.float64)
            norm_sq += float(np.sum(reference * reference))
        if mode == "int8" and name in _FLOAT_NAMES:
            max_abs = float(np.max(np.abs(array))) if array.size else 0.0
            scale = max_abs / 127.0
            quantized = (
                np.clip(np.rint(array.astype(np.float64) / scale), -127, 127).astype(
                    np.int8
                )
                if scale
                else np.zeros(array.shape, dtype=np.int8)
            )
            restored = quantized.astype(np.float64) * scale
            error_sq += float(np.sum((restored - reference) ** 2))
            entry.update(storage="|i1", scale=scale)
            array = quantized
        chunk = array.tobytes(order="C")
        entry["nbytes"] = len(chunk)
        descriptors.append(entry)
        chunks.append(chunk)
        offset += len(chunk)
    header = json.dumps(
        {"magic": "FLSTATE", "version": 1, "mode": mode, "tensors": descriptors},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(header) > MAX_JSON_BYTES:
        raise CodecError("tensor 元数据超出 1 MiB 上限")
    packed = struct.pack("!I", len(header)) + header + b"".join(chunks)
    if len(packed) > MAX_PAYLOAD_BYTES:
        raise CodecError("编码前完整包体超出 16 MiB 上限")
    payload = (
        gzip.compress(packed, compresslevel=6, mtime=0) if mode == "gzip" else packed
    )
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise CodecError("编码结果超出 16 MiB 上限")
    return payload, {
        "raw_bytes": raw_bytes,
        "encoded_bytes": len(payload),
        "encode_s": time.perf_counter() - started,
        "relative_error": math.sqrt(error_sq / norm_sq) if norm_sq else 0.0,
    }


def _unpack(payload, mode):
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise CodecError("payload 必须为字节串")
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise CodecError("payload 超出 16 MiB 上限")
    payload = bytes(payload)
    if mode != "gzip":
        return payload
    try:
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
        packed = decompressor.decompress(payload, MAX_PAYLOAD_BYTES + 1)
        if len(packed) > MAX_PAYLOAD_BYTES or decompressor.unconsumed_tail:
            raise CodecError("gzip 解压结果超出 16 MiB 上限")
        if not decompressor.eof or decompressor.unused_data:
            raise CodecError("gzip 数据截断、包含多成员或尾随数据")
        return packed
    except zlib.error as exc:
        raise CodecError("gzip 数据无效") from exc


def decode_state(payload: bytes, mode: str = "fp32", template: dict | None = None):
    """严格验证描述及字节范围后恢复 tensor；从不执行远端代码。"""
    _mode(mode)
    if template is not None:
        _validate_state(template)
    packed = _unpack(payload, mode)
    if len(packed) < 4:
        raise CodecError("编码包体缺少 JSON 长度")
    header_size = struct.unpack("!I", packed[:4])[0]
    if not 0 < header_size <= MAX_JSON_BYTES or 4 + header_size > len(packed):
        raise CodecError("JSON 长度无效")
    try:
        header = json.loads(
            packed[4 : 4 + header_size].decode("utf-8"),
            object_pairs_hook=_json_object,
            parse_constant=_bad_constant,
        )
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise CodecError("tensor JSON 无效") from exc
    if not isinstance(header, dict) or set(header) != {
        "magic",
        "version",
        "mode",
        "tensors",
    }:
        raise CodecError("tensor 包头字段无效")
    if (
        header["magic"] != "FLSTATE"
        or type(header["version"]) is not int
        or header["version"] != 1
        or header["mode"] != mode
    ):
        raise CodecError("tensor 魔数、版本或模式不匹配")
    if not isinstance(header["tensors"], list):
        raise CodecError("tensors 必须为列表")
    data = memoryview(packed)[4 + header_size :]
    state, offset = {}, 0
    decoded_bytes = 0
    for entry in header["tensors"]:
        required = {"key", "shape", "dtype", "storage", "offset", "nbytes"}
        if (
            not isinstance(entry, dict)
            or not required <= set(entry)
            or set(entry) - required - {"scale"}
        ):
            raise CodecError("tensor 描述字段无效")
        key, shape, name = entry["key"], entry["shape"], entry["dtype"]
        if not isinstance(key, str) or key in state:
            raise CodecError("tensor key 非字符串或重复")
        if not isinstance(name, str) or name not in _DTYPES:
            raise CodecError("tensor dtype 无效")
        if (
            not isinstance(shape, list)
            or len(shape) > 32
            or any(type(n) is not int or not 0 <= n <= MAX_PAYLOAD_BYTES for n in shape)
        ):
            raise CodecError("tensor shape 无效")
        count = math.prod(shape)
        decoded_bytes += count * np.dtype(_DTYPES[name][1]).itemsize
        if decoded_bytes > MAX_PAYLOAD_BYTES:
            raise CodecError("解码 tensor 数据超出上限")
        quantized = mode == "int8" and name in _FLOAT_NAMES
        expected_storage = "|i1" if quantized else _DTYPES[name][1]
        if entry["storage"] != expected_storage:
            raise CodecError("存储 dtype 与模式/原 dtype 不匹配")
        expected_bytes = count * np.dtype(expected_storage).itemsize
        if (
            type(entry["offset"]) is not int
            or entry["offset"] != offset
            or type(entry["nbytes"]) is not int
            or entry["nbytes"] != expected_bytes
        ):
            raise CodecError("tensor offset/nbytes 与 shape 不匹配")
        if offset + expected_bytes > len(data):
            raise CodecError("tensor 数据截断")
        if template is not None:
            if (
                key not in template
                or list(template[key].shape) != shape
                or _dtype_name(template[key]) != name
            ):
                raise CodecError(f"{key} 与 template 的键/shape/dtype 不一致")
        try:
            array = (
                np.frombuffer(
                    data[offset : offset + expected_bytes],
                    dtype=np.dtype(expected_storage),
                )
                .reshape(shape)
                .copy()
            )
        except (ValueError, OverflowError) as exc:
            raise CodecError("tensor shape 无法表示为有效数组") from exc
        if quantized:
            scale = entry.get("scale")
            if (
                isinstance(scale, bool)
                or not isinstance(scale, (int, float))
                or scale < 0
                or scale > float(np.finfo(np.float32).max) / 127
                or not math.isfinite(scale)
            ):
                raise CodecError("量化 scale 无效")
            if np.any(array == -128) or (scale == 0 and np.any(array)):
                raise CodecError("量化整数超出对称范围或零 scale 数据非零")
            array = (array.astype(np.float64) * scale).astype(np.float32)
        elif "scale" in entry:
            raise CodecError("未量化 tensor 不应含 scale")
        if name == "bool" and any(
            value not in (0, 1) for value in data[offset : offset + expected_bytes]
        ):
            raise CodecError("bool 字节必须为 0 或 1")
        tensor = torch.from_numpy(array).to(dtype=_DTYPES[name][0])
        if name in _FLOAT_NAMES and not bool(torch.isfinite(tensor).all().item()):
            raise CodecError(f"{key} 解码后含 NaN 或 Inf")
        state[key] = tensor
        offset += expected_bytes
    if offset != len(data):
        raise CodecError("tensor 字节区存在尾随数据")
    if template is not None and set(state) != set(template):
        raise CodecError("tensor 键集合与 template 不一致")
    return state


def _match_states(local_state, base_state):
    _validate_state(local_state)
    _validate_state(base_state)
    if set(local_state) != set(base_state):
        raise CodecError("local/base 键集合不同")
    for key in base_state:
        if (
            local_state[key].shape != base_state[key].shape
            or local_state[key].dtype != base_state[key].dtype
        ):
            raise CodecError(f"{key} 的 local/base shape 或 dtype 不同")


def compress_delta(local_state, base_state, mode="int8", residual=None):
    """返回待发送增量、统计和候选残差；ACK accepted 后才提交候选残差。"""
    started = time.perf_counter()
    _mode(mode)
    _match_states(local_state, base_state)
    floating_keys = {
        key for key, value in base_state.items() if value.is_floating_point()
    }
    if residual is not None:
        _validate_state(residual)
        if set(residual) != floating_keys:
            raise CodecError("residual 必须包含且只包含浮点状态键")
    adjusted = {}
    for key, base in base_state.items():
        local = local_state[key].detach().cpu()
        if key in floating_keys:
            delta = local.float() - base.detach().cpu().float()
            if residual is not None:
                if (
                    residual[key].shape != base.shape
                    or residual[key].dtype != torch.float32
                ):
                    raise CodecError(f"{key} 残差必须为同 shape 的 float32")
                delta = delta + residual[key].detach().cpu()
            adjusted[key] = delta
        else:
            adjusted[key] = local.clone()
    payload, info = encode_state(adjusted, mode)
    restored = decode_state(payload, mode, template=adjusted)
    new_residual = {key: adjusted[key] - restored[key] for key in floating_keys}
    info["encode_s"] = time.perf_counter() - started
    return payload, info, new_residual


def decode_delta(payload, base_state, mode="int8"):
    """还原相对 base 的模型更新，结果为 CPU tensor，dtype 与 base 相同。"""
    _validate_state(base_state)
    delta = decode_state(payload, mode)
    if set(delta) != set(base_state):
        raise CodecError("增量与 base 键集合不同")
    result = {}
    for key, base in base_state.items():
        value = delta[key]
        if value.shape != base.shape:
            raise CodecError(f"{key} 增量 shape 与 base 不匹配")
        if base.is_floating_point():
            if value.dtype != torch.float32:
                raise CodecError(f"{key} 浮点增量必须为 float32")
            value = (base.detach().cpu().float() + value).to(base.dtype)
        elif value.dtype != base.dtype:
            raise CodecError(f"{key} 非浮点状态 dtype 与 base 不匹配")
        result[key] = value
    _validate_state(result)
    return result
