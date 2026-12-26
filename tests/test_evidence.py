"""负对照：错误身份、环路与统计不应被当成合格结果。"""

from pathlib import Path
import unittest
from unittest.mock import patch

from common import client_dataset
from retest import plan
from ring import receive_model
from verify_runs import check_ring, check_layer


class EvidenceTests(unittest.TestCase):
    @patch("common.load_dataset")
    def test_no_test_identity(self, load):
        with self.assertRaises(ValueError):
            client_dataset("data/test_data.pt", "test")
        load.assert_not_called()

    @patch("ring.recv_message")
    def test_ring_rejects_bad_source_or_round(self, recv):
        for sender, number in [(True, 1), (3, 1), (1, 1.0), (1, False)]:
            recv.return_value = (
                {"type": "ring_model", "round": number, "from": sender},
                b"",
                {},
            )
            with self.assertRaises(ValueError):
                receive_model(None, 2, 1, {})

    @patch("verify_runs.events")
    def test_route_or_missing_frame(self, read):
        rows = [
            {
                "event": "ring_sent",
                "round": r,
                "node": i,
                "to": i % 3 + 1,
                "metrics": {"examples_seen": 20000},
                "wire_bytes": 800,
            }
            for r in (1, 2, 3)
            for i in (1, 2, 3)
        ]
        read.side_effect = lambda path, name: [
            row for row in rows if name == f"client{row['node']}"
        ]
        self.assertEqual(check_ring(Path(".")), 7200)
        rows[-1]["to"] = 2
        with self.assertRaises(ValueError):
            check_ring(Path("."))
        rows.pop()
        with self.assertRaises(ValueError):
            check_ring(Path("."))

    def test_wrong_participant_count(self):
        row = {"round": 1, "participants": ["client1"], "samples": 20000}
        with self.assertRaises(ValueError):
            check_layer(row, ["client1", "client2"], 20000)

    def test_plan(self):
        self.assertEqual(len(plan(False)), 7)
        self.assertEqual(len(plan(True)), 23)
        self.assertTrue(plan(False).items() <= plan(True).items())
