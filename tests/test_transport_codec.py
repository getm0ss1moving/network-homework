"""TCP 帧、无 pickle 张量编码与误差反馈的边界回归。"""

import gzip
import json
import socket
import struct
import threading
import unittest

import torch

import codec
import transport


class BufferSocket:
    """保留真实字节语义的小型测试替身，支持逐字节读入。"""

    def __init__(self, data=b"", fragment=1):
        self.data = bytearray(data)
        self.fragment = fragment

    def sendall(self, data):
        self.data.extend(data)

    def recv(self, size):
        size = min(size, self.fragment, len(self.data))
        result = bytes(self.data[:size])
        del self.data[:size]
        return result


def frame_bytes(meta, payload=b""):
    sock = BufferSocket()
    stats = transport.send_message(sock, meta, payload)
    return bytes(sock.data), stats


def rewrite_tensor_header(payload, rewrite):
    size = struct.unpack("!I", payload[:4])[0]
    header = json.loads(payload[4 : 4 + size])
    rewrite(header)
    encoded = json.dumps(header, allow_nan=False, separators=(",", ":")).encode()
    return struct.pack("!I", len(encoded)) + encoded + payload[4 + size :]


class TransportTests(unittest.TestCase):
    def test_fragmented_and_coalesced_frames(self):
        first, first_stats = frame_bytes({"client": "甲", "round": 1}, b"abc\x00xyz")
        second, _ = frame_bytes({"kind": "ack", "accepted": True})
        sock = BufferSocket(first + second, fragment=1)
        meta, payload, stats = transport.recv_message(sock)
        self.assertEqual(meta, {"client": "甲", "round": 1})
        self.assertEqual(payload, b"abc\x00xyz")
        self.assertEqual(stats["wire_bytes"], len(first))
        self.assertEqual(stats["wire_bytes"], first_stats["wire_bytes"])
        self.assertEqual(stats["payload_bytes"], 7)
        self.assertAlmostEqual(
            stats["duration_s"], stats["wait_s"] + stats["receive_s"]
        )
        self.assertEqual(
            transport.recv_message(sock)[:2], ({"kind": "ack", "accepted": True}, b"")
        )
        with self.assertRaises(EOFError):
            transport.recv_message(sock)

    def test_eof_at_header_and_body(self):
        frame, _ = frame_bytes({}, b"payload")
        for position in (0, 1, 7, 8, 10, len(frame) - 1):
            with self.subTest(position=position), self.assertRaises(EOFError):
                transport.recv_message(BufferSocket(frame[:position]))

    def test_oversized_and_invalid_lengths_rejected_before_body(self):
        for size in (0, 3, transport.MAX_FRAME_BYTES + 1, 2**64 - 1):
            with self.subTest(size=size), self.assertRaises(transport.ProtocolError):
                transport.recv_message(BufferSocket(struct.pack("!Q", size)))
        for json_size in (0, 100, transport.MAX_JSON_BYTES + 1):
            with (
                self.subTest(json_size=json_size),
                self.assertRaises(transport.ProtocolError),
            ):
                transport.recv_message(BufferSocket(struct.pack("!QI", 8, json_size)))

    def test_corrupt_hash_rejected(self):
        frame, _ = frame_bytes({}, b"abc")
        with self.assertRaisesRegex(transport.ProtocolError, "SHA-256"):
            transport.recv_message(BufferSocket(frame[:-1] + b"X"))

    def test_invalid_envelope_rejected(self):
        valid, _ = frame_bytes({}, b"abc")
        json_size = struct.unpack("!I", valid[8:12])[0]
        original = json.loads(valid[12 : 12 + json_size])
        for key, value in (
            ("magic", "wrong"),
            ("version", True),
            ("payload_bytes", 99),
            ("payload_sha256", "?" * 64),
            ("meta", []),
        ):
            changed = dict(original, **{key: value})
            raw = json.dumps(changed).encode()
            frame = struct.pack("!QI", 4 + len(raw) + 3, len(raw)) + raw + b"abc"
            with self.subTest(key=key), self.assertRaises(transport.ProtocolError):
                transport.recv_message(BufferSocket(frame))

    def test_metadata_validation(self):
        for meta in ([], {1: "x"}, {"v": float("nan")}, {"v": (1, 2)}):
            with self.subTest(meta=meta), self.assertRaises(transport.ProtocolError):
                transport.send_message(BufferSocket(), meta)
        for value in (-1, float("nan"), float("inf"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                transport.send_message(BufferSocket(), {}, bandwidth_mbps=value)
        with self.assertRaises(transport.ProtocolError):
            transport.send_message(BufferSocket(), {}, bytes(transport.MAX_FRAME_BYTES))

    def test_socket_timeout_propagates(self):
        class TimeoutSocket:
            def recv(self, size):
                raise socket.timeout("模拟超时")

        with self.assertRaises(socket.timeout):
            transport.recv_message(TimeoutSocket())

    def test_real_tcp_roundtrip_pacing_and_delay(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.addCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        client = socket.create_connection(listener.getsockname(), timeout=3)
        self.addCleanup(client.close)
        server, _ = listener.accept()
        self.addCleanup(server.close)
        server.settimeout(3)
        outcomes, failures = {}, []

        def sender():
            try:
                outcomes["send"] = transport.send_message(
                    client,
                    {"kind": "update"},
                    b"x" * 8192,
                    bandwidth_mbps=1,
                    latency_ms=30,
                )
                transport.send_message(client, {"kind": "done"})
            except BaseException as exc:
                failures.append(exc)

        thread = threading.Thread(target=sender)
        thread.start()
        meta, payload, stats = transport.recv_message(server)
        self.assertEqual(meta, {"kind": "update"})
        self.assertEqual(payload, b"x" * 8192)
        self.assertEqual(transport.recv_message(server)[0], {"kind": "done"})
        thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(failures, [])
        expected = 0.03 + outcomes["send"]["wire_bytes"] / 125_000
        self.assertGreaterEqual(outcomes["send"]["duration_s"], expected - 0.005)
        self.assertGreaterEqual(stats["wait_s"], 0.02)
        self.assertEqual(stats["wire_bytes"], outcomes["send"]["wire_bytes"])


class CodecTests(unittest.TestCase):
    def setUp(self):
        self.state = {
            "layer.weight": torch.tensor([[0.5, -1.25, 2], [0, 0.125, -0.75]]),
            "空": torch.empty((0, 2)),
            "scalar": torch.tensor(3.25),
            "count": torch.tensor(7, dtype=torch.int64),
            "mask": torch.tensor([True, False]),
        }

    def test_fp32_and_gzip_roundtrip(self):
        for mode in ("fp32", "gzip"):
            with self.subTest(mode=mode):
                payload, info = codec.encode_state(self.state, mode)
                restored = codec.decode_state(payload, mode, self.state)
                self.assertEqual(info["encoded_bytes"], len(payload))
                self.assertEqual(info["raw_bytes"], 38)
                self.assertGreaterEqual(info["encode_s"], 0)
                for key, original in self.state.items():
                    self.assertTrue(torch.equal(restored[key], original), key)
                self.assertEqual(codec.encode_state(self.state, mode)[0], payload)

    def test_supported_dtypes_noncontiguous(self):
        state = {
            name: torch.tensor(
                [0, 1, -1] if name != "uint8" else [0, 1, 255], dtype=dtype
            )
            for name, (dtype, _) in codec._DTYPES.items()
            if name != "bool"
        }
        state["transpose"] = torch.arange(12, dtype=torch.float32).reshape(3, 4).T
        payload, _ = codec.encode_state(state)
        restored = codec.decode_state(payload, template=state)
        for key, value in state.items():
            self.assertEqual(restored[key].dtype, value.dtype)
            self.assertTrue(torch.equal(restored[key], value))

    def test_int8_error_bound_and_zero(self):
        state = {
            "w": torch.linspace(-2, 2, 1001),
            "zero": torch.zeros(8),
            "count": torch.tensor(12, dtype=torch.int64),
        }
        payload, info = codec.encode_state(state, "int8")
        restored = codec.decode_state(payload, "int8", state)
        self.assertLessEqual(
            float((restored["w"] - state["w"]).abs().max()), 2 / 254 + 1e-6
        )
        self.assertTrue(torch.equal(restored["zero"], state["zero"]))
        self.assertTrue(torch.equal(restored["count"], state["count"]))
        measured = float(
            torch.linalg.vector_norm(restored["w"] - state["w"])
            / torch.linalg.vector_norm(state["w"])
        )
        self.assertAlmostEqual(info["relative_error"], measured, places=6)
        self.assertLess(len(payload), info["raw_bytes"])

    def test_template_key_shape_dtype_validation(self):
        payload, _ = codec.encode_state(self.state)
        templates = [
            dict(self.state, extra=torch.zeros(1)),
            {key: value for key, value in self.state.items() if key != "scalar"},
            dict(self.state, scalar=torch.zeros(1)),
            dict(self.state, scalar=torch.tensor(3.25, dtype=torch.float64)),
        ]
        for index, template in enumerate(templates):
            with self.subTest(index=index), self.assertRaises(codec.CodecError):
                codec.decode_state(payload, template=template)

    def test_nonfinite_and_unsupported_inputs(self):
        for number in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(number=number), self.assertRaises(codec.CodecError):
                codec.encode_state({"w": torch.tensor(number)})
        for state in (
            {1: torch.ones(1)},
            {"w": [1]},
            {"w": torch.tensor(1j)},
            {"w": torch.tensor(1e300, dtype=torch.float64)},
        ):
            with self.subTest(state=state), self.assertRaises(codec.CodecError):
                codec.encode_state(state)

    def test_nonfinite_raw_data_rejected(self):
        payload, _ = codec.encode_state({"w": torch.tensor([1.0])})
        corrupted = payload[:-4] + struct.pack("<f", float("nan"))
        with self.assertRaises(codec.CodecError):
            codec.decode_state(corrupted)

    def test_corrupt_tensor_metadata_and_lengths(self):
        payload, _ = codec.encode_state({"w": torch.ones(2)})
        changes = [
            lambda h: h["tensors"][0].update(shape=[3]),
            lambda h: h["tensors"][0].update(shape=[-1]),
            lambda h: h["tensors"][0].update(shape=[True]),
            lambda h: h["tensors"][0].update(shape=[2**31]),
            lambda h: h["tensors"][0].update(dtype="object"),
            lambda h: h["tensors"][0].update(storage=">f4"),
            lambda h: h["tensors"][0].update(offset=1),
            lambda h: h["tensors"][0].update(nbytes=4),
            lambda h: h["tensors"].append(h["tensors"][0].copy()),
            lambda h: h.update(version=True),
        ]
        for index, change in enumerate(changes):
            with self.subTest(index=index), self.assertRaises(codec.CodecError):
                codec.decode_state(rewrite_tensor_header(payload, change))
        for bad in (
            b"",
            payload[:3],
            payload[:-1],
            payload + b"x",
            struct.pack("!I", codec.MAX_JSON_BYTES + 1),
        ):
            with self.subTest(length=len(bad)), self.assertRaises(codec.CodecError):
                codec.decode_state(bad)

    def test_quantization_metadata_rejected(self):
        payload, _ = codec.encode_state({"w": torch.zeros(2)}, "int8")
        for scale in (-1, True, "1", 1e300, 10**400):
            changed = rewrite_tensor_header(
                payload, lambda h: h["tensors"][0].update(scale=scale)
            )
            with self.subTest(scale=scale), self.assertRaises(codec.CodecError):
                codec.decode_state(changed, "int8")
        with self.assertRaises(codec.CodecError):
            codec.decode_state(payload[:-1] + b"\x01", "int8")
        with self.assertRaises(codec.CodecError):
            codec.decode_state(payload, "fp32")

    def test_gzip_truncation_trailing_members_and_bomb(self):
        payload, _ = codec.encode_state(self.state, "gzip")
        for bad in (
            payload[:-1],
            payload + b"x",
            payload + payload,
            gzip.compress(bytes(codec.MAX_PAYLOAD_BYTES + 1)),
        ):
            with self.subTest(length=len(bad)), self.assertRaises(codec.CodecError):
                codec.decode_state(bad, "gzip")

    def test_size_limit_and_empty_state(self):
        with self.assertRaises(codec.CodecError):
            codec.encode_state({"w": torch.zeros(codec.MAX_PAYLOAD_BYTES // 4 + 1)})
        with self.assertRaises(codec.CodecError):
            codec.decode_state(bytes(codec.MAX_PAYLOAD_BYTES + 1))
        for mode in ("fp32", "gzip", "int8"):
            self.assertEqual(
                codec.decode_state(codec.encode_state({}, mode)[0], mode), {}
            )
        empty, _ = codec.encode_state({"w": torch.empty(0)})
        invalid = rewrite_tensor_header(
            empty, lambda h: h["tensors"][0].update(shape=[0] + [16_777_216] * 31)
        )
        with self.assertRaises(codec.CodecError):
            codec.decode_state(invalid)

    def test_delta_roundtrip_and_feedback_commit_is_explicit(self):
        base = {
            "w": torch.linspace(-1, 1, 101),
            "count": torch.tensor(4, dtype=torch.int64),
        }
        local = {
            "w": base["w"] + torch.sin(torch.arange(101)) * 0.1,
            "count": torch.tensor(5, dtype=torch.int64),
        }
        residual = {"w": torch.zeros_like(base["w"])}
        for mode in ("fp32", "gzip", "int8"):
            payload, info, candidate = codec.compress_delta(local, base, mode, residual)
            restored = codec.decode_delta(payload, base, mode)
            self.assertTrue(torch.equal(residual["w"], torch.zeros_like(residual["w"])))
            self.assertIsNot(candidate, residual)
            self.assertEqual(restored["count"].item(), 5)
            self.assertTrue(
                torch.allclose(restored["w"] + candidate["w"], local["w"], atol=1e-7)
            )
            self.assertEqual(info["encoded_bytes"], len(payload))

    def test_feedback_improves_repeated_quantized_deltas(self):
        base = {"w": torch.zeros(1024)}
        local = {"w": torch.linspace(-0.1, 0.1, 1024)}
        residual = {"w": torch.zeros(1024)}
        baseline_sum = torch.zeros(1024)
        feedback_sum = torch.zeros(1024)
        for _ in range(20):
            plain, _, _ = codec.compress_delta(local, base, "int8", None)
            corrected, _, candidate = codec.compress_delta(
                local, base, "int8", residual
            )
            baseline_sum += codec.decode_delta(plain, base, "int8")["w"]
            feedback_sum += codec.decode_delta(corrected, base, "int8")["w"]
            residual = candidate  # 模拟收到 accepted=True 后提交候选残差。
        expected = local["w"] * 20
        self.assertLess(
            torch.linalg.vector_norm(feedback_sum - expected).item(),
            torch.linalg.vector_norm(baseline_sum - expected).item() / 5,
        )

    def test_delta_invalid_shape_and_residual(self):
        base = {"w": torch.zeros(3)}
        with self.assertRaises(codec.CodecError):
            codec.compress_delta({"w": torch.ones(4)}, base)
        for residual in (
            {},
            {"w": torch.zeros(4)},
            {"w": torch.zeros(3, dtype=torch.float64)},
        ):
            with self.subTest(residual=residual), self.assertRaises(codec.CodecError):
                codec.compress_delta({"w": torch.ones(3)}, base, residual=residual)
        payload, _, _ = codec.compress_delta({"w": torch.ones(3)}, base)
        with self.assertRaises(codec.CodecError):
            codec.decode_delta(payload, {"w": torch.zeros(4)})


if __name__ == "__main__":
    unittest.main()
