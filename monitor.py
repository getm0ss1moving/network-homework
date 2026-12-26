"""从一次中心式实验的真实 JSONL 事件生成监测页，用无头浏览器截图。"""

import argparse
import html
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile


WIDTH, HEIGHT = 1500, 650


def page(folder):
    source = folder / "server.log"
    raw = [
        json.loads(x)
        for x in source.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    listen = next(x for x in raw if x["event"] == "listening")
    events = [
        x
        for x in raw
        if x["event"] in ("broadcast", "update_received") and x["round"] == 1
    ]
    scores = [x for x in raw if x["event"] == "evaluation"]
    rounds = [x for x in raw if x["event"] == "aggregated"]
    clients = ["client1", "client2", "client3"]
    for kind in ("broadcast", "update_received"):
        if sorted(x["client_id"] for x in events if x["event"] == kind) != clients:
            raise ValueError("首轮必须包含三个客户端各一次下发与回传")
    if any([x["round"] for x in rows] != [1, 2, 3] for rows in (scores, rounds)):
        raise ValueError("实验必须有连续三轮评估与聚合")
    if not all(sorted(x["participants"]) == clients for x in rounds):
        raise ValueError("该页面展示三端完整参与的实验")
    if (
        len({x["test_samples"] for x in scores}) != 1
        or len({x["samples"] for x in rounds}) != 1
    ):
        raise ValueError("样本数在各轮之间变化")
    meta = html.escape(
        f"{folder.name}/server.log  ·  JSONL  ·  {listen['time'][:10]}  ·  {listen['host']}:{listen['port']}"
    )
    rows = []
    for event in events:
        send = event["event"] == "broadcast"
        duration = f"{event['duration_s'] * 1000:.3f}" if send else "—"
        wait = "—" if send else f"{event['wait_s']:.3f}"
        receive = "—" if send else f"{event['receive_s'] * 1000:.3f}"
        cells = (
            event["time"][11:19],
            "广播" if send else "回传",
            event["client_id"],
            f"{event['payload_bytes']:,}",
            f"{event['wire_bytes']:,}",
            duration,
            wait,
            receive,
        )
        rows.append(
            "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in cells) + "</tr>"
        )
    summary = "".join(
        f"<div><b>第 {s['round']} 轮</b><strong>{s['accuracy']:.2%}</strong>"
        f"<span>累计 {s['elapsed_s']:.3f} s</span></div>"
        for s in scores
    )
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>中心训练网络监测</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;color:#132f48;background:#f7fafb;font:23px Arial,"PingFang SC",sans-serif;
font-variant-numeric:tabular-nums;padding:25px 38px 0;border-top:8px solid #087f7b}}
header,footer,section,section div{{display:flex;align-items:center;justify-content:space-between}}
header{{height:48px}}h1{{font-size:34px;letter-spacing:.3px;margin:0}}header span,footer{{color:#405d71;font-size:21px}}
table{{border-collapse:collapse;width:100%;margin-top:17px;background:white;font-size:25px}}
td,th{{text-align:right;height:54px;padding:0 18px;border-bottom:1px solid #d2e2e8}}
th{{background:#183c56;color:white;font-size:21px;font-weight:500;height:48px}}
td:nth-child(-n+3),th:nth-child(-n+3){{text-align:left}}
td:nth-child(2){{font-weight:600}}tr:nth-child(n+4) td:nth-child(2){{color:#00786e}}
tr:nth-child(4) td{{border-top:2px solid #8db9b9}}td:nth-child(1){{color:#486274}}
section{{margin-top:21px;padding:19px 0;background:#e0f2f0}}
section div{{width:33.333%;padding:0 30px;border-right:1px solid #94c9c4}}
section div:last-child{{border:0}}strong{{font-size:35px;color:#006c66}}section span{{color:#3c5967;font-size:21px}}
footer{{margin-top:19px;line-height:30px}}
</style><header><h1>中心训练网络监测　<span style="font-size:27px;color:#00786e">第 1 轮收发明细</span></h1>
<span>{meta}</span></header>
<table><thead><tr><th>时刻</th><th>事件</th><th>节点</th><th>Payload (B)</th><th>整帧 (B)</th>
<th>广播 (ms)</th><th>等待 (s)</th><th>接收 (ms)</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
<section>{summary}</section><footer><span>每轮聚合 {rounds[0]["samples"]:,} 条训练样本　·　准确率按 {scores[0]["test_samples"]:,} 条测试样本计算</span>
<span>等待计至首字节到达　·　接收含完整帧校验</span></footer></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--png", action="store_true", help="通过本机 Chrome 或 Chromium 自动截图"
    )
    args = parser.parse_args()
    browser = (
        shutil.which("google-chrome")
        or shutil.which("chromium")
        or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    )
    document = args.folder.resolve() / "monitor.html"
    document.write_text(page(args.folder.resolve()), encoding="utf-8")
    if not args.png:
        print(document)
        return
    if not Path(browser).is_file():
        parser.error(f"请先安装 Chrome 或 Chromium。已生成 {document}")
    with tempfile.TemporaryDirectory(dir=args.folder.resolve()) as tmp:
        shot = Path(tmp) / "capture.png"
        subprocess.run(
            [
                browser,
                "--headless",
                "--disable-background-networking",
                "--disable-sync",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                f"--user-data-dir={tmp}/profile",
                f"--window-size={WIDTH},{HEIGHT}",
                f"--screenshot={shot}",
                document.as_uri(),
            ],
            check=True,
            timeout=35,
        )
        if struct.unpack(">II", shot.read_bytes()[16:24]) != (WIDTH, HEIGHT):
            raise ValueError("浏览器输出尺寸不符")
        shot.replace(document.with_suffix(".png"))
    print(document.with_suffix(".png"))


if __name__ == "__main__":
    main()
