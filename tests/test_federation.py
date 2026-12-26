"""聚合器集成测试：真实socket字节流，验证错轮、超时及quorum语义。"""

import concurrent.futures as cf
import socket
import threading
import time
import unittest
from unittest.mock import Mock, patch
import torch
from federation import Federation, close_socket, register, receive_ack
from codec import compress_delta
from transport import send_message, recv_message
from common import state_hash


class FederationTests(unittest.TestCase):
    def experiment(self, specifications, timeout=0.3, quorum=1, mode="fp32"):
        base = {"x": torch.tensor([0.0])}
        f = Federation.__new__(Federation)
        f.role = "test"
        f.expected = set(specifications)
        f.peers = {}
        f.pool = cf.ThreadPoolExecutor(max_workers=len(specifications))
        f.listener = socket.socket()
        threads = []
        downloads = []
        acks = []

        def peer(sock, cid, options):
            try:
                cmd, _, received = recv_message(sock)
                downloads.append(received["wire_bytes"])
                if options.get("delay"):
                    time.sleep(options["delay"])
                local = {"x": torch.tensor([options.get("value", 1.0)])}
                codec = options.get("codec", cmd["upload_codec"])
                body, _, _ = compress_delta(local, base, codec)
                send_message(
                    sock,
                    {
                        "type": "update",
                        "round": options.get("round", cmd["round"]),
                        "base_hash": cmd["base_hash"],
                        "client_id": cid,
                        "samples": options.get("samples", 1),
                        "codec": codec,
                    },
                    body,
                )
                _, _, ack_stats = recv_message(sock)
                acks.append(ack_stats["wire_bytes"])
            except (OSError, EOFError):
                pass
            finally:
                close_socket(sock)

        for cid, options in specifications.items():
            a, b = socket.socketpair()
            a.settimeout(1)
            b.settimeout(1)
            f.peers[cid] = {"socket": a, "samples": options.get("samples", 1)}
            t = threading.Thread(target=peer, args=(b, cid, options))
            t.start()
            threads.append(t)
        started = time.monotonic()
        try:
            state, stats = f.round(
                base, 1, timeout=timeout, min_clients=quorum, mode=mode
            )
            elapsed = time.monotonic() - started
        finally:
            f.close()
            for t in threads:
                t.join()
        self.assertEqual(stats["download_wire_bytes"], sum(downloads))
        self.assertEqual(stats["ack_wire_bytes"], sum(acks))
        return base, state, stats, elapsed

    def test_invalid_quorum_rejected(self):
        f = Federation.__new__(Federation)
        f.expected = {"client1"}
        f.peers = {}
        for q in (0, -1, 2):
            with self.assertRaises(ValueError):
                f.round({"x": torch.tensor([0.0])}, 1, min_clients=q)

    def test_partial_deadline_renormalizes(self):
        _, state, stats, elapsed = self.experiment(
            {
                "client1": {"value": 2.0, "samples": 2},
                "client2": {"value": 8.0, "samples": 1},
                "client3": {"delay": 0.8},
            },
            timeout=0.3,
            quorum=2,
        )
        self.assertEqual(state["x"].item(), 4.0)
        self.assertEqual(stats["participants"], ["client1", "client2"])
        self.assertEqual(stats["dropped"], ["client3"])
        self.assertLess(elapsed, 0.65)

    def test_wrong_round_rejected(self):
        for number in (0, True, 1.0):
            with self.subTest(number=number):
                base, state, stats, _ = self.experiment({"client1": {"round": number}})
                self.assertEqual(state_hash(base), state_hash(state))
                self.assertTrue(stats["skipped"])

    def test_upload_codec_must_match_command(self):
        base, state, stats, _ = self.experiment({"client1": {"codec": "gzip"}})
        self.assertEqual(state_hash(base), state_hash(state))
        self.assertTrue(stats["skipped"])
        self.assertGreater(stats["upload_wire_bytes"], 0)
        _, state, stats, _ = self.experiment({"client1": {}}, mode="gzip")
        self.assertEqual(state["x"].item(), 1.0)
        self.assertEqual(stats["participants"], ["client1"])

    def test_registration_recovers_after_invalid_id_or_failed_welcome(self):
        for bad_id in ([], "client1"):
            with self.subTest(bad_id=bad_id):
                listener = Mock()
                listener.getsockname.return_value = ("127.0.0.1", 9000)
                attempts = [socket.socketpair(), socket.socketpair()]
                for (server, peer), cid in zip(attempts, (bad_id, "client1")):
                    self.addCleanup(server.close)
                    self.addCleanup(peer.close)
                    peer.settimeout(1)
                    send_message(
                        peer, {"type": "hello", "client_id": cid, "samples": 1}
                    )
                listener.accept.side_effect = [
                    (s, ("127.0.0.1", i)) for i, (s, _) in enumerate(attempts)
                ]

                def send_welcome(sock, meta):
                    if sock is attempts[0][0]:
                        raise BrokenPipeError("注册时对端断开")
                    return send_message(sock, meta)

                with (
                    patch("federation.socket.socket", return_value=listener),
                    patch("federation.send_message", side_effect=send_welcome),
                ):
                    federation = Federation("127.0.0.1", 9000, ["client1"])
                self.addCleanup(federation.close)
                self.assertIs(federation.peers["client1"]["socket"], attempts[1][0])
                self.assertEqual(
                    recv_message(attempts[1][1])[0],
                    {"type": "welcome", "client_id": "client1"},
                )

    def test_registration_checks_welcome_identity(self):
        client, server = socket.socketpair()
        with client, server:
            send_message(server, {"type": "welcome", "client_id": "client2"})
            with self.assertRaises(ValueError):
                register(client, "client1", 1)

    def test_ack_requires_integer_round_and_boolean_accepted(self):
        for number, accepted in (
            (True, True),
            (1.0, True),
            (2, True),
            (1, "false"),
            (1, 1),
            (1, None),
        ):
            client, server = socket.socketpair()
            with client, server, self.subTest(number=number, accepted=accepted):
                send_message(
                    server, {"type": "ack", "round": number, "accepted": accepted}
                )
                with self.assertRaises(ValueError):
                    receive_ack(client, 1)
        client, server = socket.socketpair()
        with client, server:
            for accepted in (False, True):
                send_message(server, {"type": "ack", "round": 1, "accepted": accepted})
                self.assertIs(receive_ack(client, 1), accepted)

    def test_zero_updates_preserves_model(self):
        base, state, stats, elapsed = self.experiment(
            {"client1": {"delay": 0.6}}, timeout=0.2
        )
        self.assertEqual(state_hash(base), state_hash(state))
        self.assertTrue(stats["skipped"])
        self.assertEqual(stats["samples"], 0)
        self.assertLess(elapsed, 0.5)

    def test_insufficient_quorum_preserves_model(self):
        base, state, stats, _ = self.experiment(
            {"client1": {"value": 5.0}, "client2": {"delay": 0.6}},
            timeout=0.2,
            quorum=2,
        )
        self.assertEqual(state_hash(base), state_hash(state))
        self.assertTrue(stats["skipped"])


if __name__ == "__main__":
    unittest.main()
