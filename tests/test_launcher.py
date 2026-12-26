"""只测启动与记录逻辑，不依赖课程数据、不发起训练或监听。"""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import run


class LauncherTests(unittest.TestCase):
    def test_fresh_output_and_default_data(self):
        first, second = run.parse_args([]), run.parse_args([])
        self.assertEqual(first.data_dir, run.ROOT / "data")
        self.assertEqual(first.output.parent, run.ROOT / "runs")
        self.assertNotEqual(first.output, second.output)
        with tempfile.TemporaryDirectory() as dest, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                run.parse_args(["--output", dest])

    def test_straggler_defaults_and_overrides(self):
        args = run.parse_args(["--straggler"])
        self.assertEqual((args.timeout, args.min_clients, args.limit), (3, 2, 2000))
        args = run.parse_args(
            ["--straggler", "--timeout", "8", "--min-clients", "3", "--limit", "0"]
        )
        self.assertEqual((args.timeout, args.min_clients, args.limit), (8, 3, 0))

    def test_invalid_arguments(self):
        for cmd in (
            "--rounds 0",
            "--threads 0",
            "--batch-size -1",
            "--timeout nan",
            "--lr inf",
            "--limit -1",
            "--topology hierarchical --min-clients 3",
            "--topology ring --straggler",
            "--topology ring --mode int8",
        ):
            with (
                self.subTest(cmd=cmd),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                run.parse_args(cmd.split())

    def test_live_log_keeps_raw_data(self):
        row = dict(
            event="update_received",
            round=2,
            client_id="client3",
            payload_bytes=64,
            wire_bytes=100,
            wait_s=2.0,
            receive_s=0.001,
        )
        source = json.dumps(row) + "\n"
        with (
            tempfile.TemporaryDirectory() as temp,
            redirect_stdout(io.StringIO()) as display,
        ):
            path = Path(temp) / "server.log"
            run.stream_log("server", io.StringIO(source), path)
            self.assertEqual(path.read_text(), source)
            for item in (
                "client3",
                "第 2 轮",
                "payload=64",
                "wire=100",
                "wait=2",
                "receive=0.001",
            ):
                self.assertIn(item, display.getvalue())

    def test_child_failure_even_if_all_exited(self):
        proc = Mock()
        proc.poll.return_value = 2
        with self.assertRaisesRegex(RuntimeError, "client1"):
            run.wait_for_nodes([("client1", proc, [])], [], 0)

    def test_skipped_rounds_fail_even_if_nodes_exited_cleanly(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            data = Path(temp)
            for name in ("client1", "client2", "client3", "test"):
                (data / f"{name}_data.pt").touch()
            out = data / "output"
            args = run.parse_args(
                ["--data-dir", temp, "--output", str(out), "--rounds", "1"]
            )

            def fake_child(*args, **kwargs):
                (out / "metrics.json").write_text('{"rounds":[{"skipped":true}]}')
                proc = Mock(pid=1, stdout=io.StringIO())
                proc.poll.return_value = 0
                return proc

            with (
                patch.object(run, "parse_args", return_value=args),
                patch.object(run, "free_ports", return_value=[1000, 1001, 1002]),
                patch.object(run.subprocess, "Popen", side_effect=fake_child),
            ):
                with self.assertRaisesRegex(RuntimeError, "所有轮次"):
                    run.main()


if __name__ == "__main__":
    unittest.main()
