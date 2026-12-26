import unittest
import torch
from common import weighted_average, client_dataset, state_hash
from codec import compress_delta, decode_delta


class BusinessTests(unittest.TestCase):
    def test_weight_by_samples(self):
        a = {"x": torch.tensor([1.0, 3.0])}
        b = {"x": torch.tensor([5.0, 7.0])}
        self.assertTrue(
            torch.equal(
                weighted_average([(a, 1), (b, 3)])["x"], torch.tensor([4.0, 6.0])
            )
        )

    def test_empty_aggregation_rejected(self):
        with self.assertRaises(ValueError):
            weighted_average([])

    def test_partial_renormalization(self):
        a = {"x": torch.tensor([2.0])}
        b = {"x": torch.tensor([8.0])}
        self.assertEqual(weighted_average([(a, 100), (b, 200)])["x"].item(), 6.0)

    def test_hierarchical_weight_equivalence(self):
        items = [({"x": torch.tensor([float(i)])}, i + 1) for i in range(6)]
        a = weighted_average(items[:3])
        b = weighted_average(items[3:])
        hier = weighted_average([(a, 6), (b, 15)])
        self.assertTrue(torch.allclose(hier["x"], weighted_average(items)["x"]))

    def test_client_path_isolation(self):
        for name in ["client2_data.pt", "test_data.pt"]:
            with self.assertRaises(ValueError):
                client_dataset(name, "client1")

    def test_delta_reconstruction(self):
        base = {"x": torch.tensor([1.0, 2.0])}
        local = {"x": torch.tensor([1.5, 2.25])}
        payload, _, _ = compress_delta(local, base, "fp32")
        self.assertTrue(
            torch.equal(decode_delta(payload, base, mode="fp32")["x"], local["x"])
        )

    def test_feedback_candidate_not_committed_by_encoding(self):
        base = {"x": torch.zeros(3)}
        local = {"x": torch.tensor([0.1, 0.2, 0.3])}
        old = {"x": torch.tensor([0.01, 0.01, 0.01])}
        saved = old["x"].clone()
        compress_delta(local, base, "int8", old)
        self.assertTrue(torch.equal(old["x"], saved))

    def test_hash_order_independent(self):
        a = {"b": torch.tensor([2.0]), "a": torch.tensor([1.0])}
        self.assertEqual(state_hash(a), state_hash(dict(reversed(list(a.items())))))


if __name__ == "__main__":
    unittest.main()
