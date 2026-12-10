"""重新运行五屏演示，按屏暂停供人工截取真实终端；不生成或伪造截图。"""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TITLES = ['中心训练', '环形拓扑', '两级聚合', '掉队容错', '模型推理']


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def records(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def launch(output, name, extra):
    target = output / name
    command = [sys.executable, '-u', str(ROOT / 'run.py'), '--output', str(target), *extra]
    print(f'正在实际运行 {name}，节点日志保存在 {target.relative_to(ROOT)} ...', flush=True)
    with (output / f'{name}_launcher.log').open('w', encoding='utf-8') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    return target


def heading(directory, title):
    launch_data = read_json(directory / 'launch.json')
    summary = read_json(directory / 'summary.json')
    config = launch_data['config']
    lines = [f'TCP 联邦学习真实运行 | {title}',
             '段泽羽 524030910150 / 葛思 524030910149',
             f'证据目录: {directory.relative_to(ROOT)}',
             f'配置: seed={config["seed"]} rounds={config["rounds"]} epochs={config["epochs"]}'
             f' limit={config["limit"]} mode={config["mode"]} TCP=127.0.0.1',
             '本屏为刚完成运行的日志摘录；完整原始 JSONL 未改写。']
    processes = launch_data['processes']
    for i in range(0, len(processes), 3):
        lines.append('  '.join(f'{p["name"]}:PID={p["pid"]}' for p in processes[i:i+3]))
    return lines, summary


def metric_lines(directory):
    return [f'round={r["round"]}  accuracy={r["accuracy"]:.2%}  elapsed={r["elapsed_s"]:.3f}s'
            for r in read_json(directory / 'metrics.json')['rounds']]


def central_panel(directory):
    lines, summary = heading(directory, '01 中心训练')
    lines.append('server.log 第1轮完整发送/接收事件，单位 B、s:')
    for row in records(directory / 'server.log'):
        if row.get('round') != 1:
            continue
        if row['event'] == 'broadcast':
            lines.append(f'SEND r=1 {row["client_id"]} payload={row["payload_bytes"]} '
                         f'wire={row["wire_bytes"]} send_s={row["duration_s"]:.6f}')
        elif row['event'] == 'update_received':
            lines.append(f'RECV r=1 {row["client_id"]} payload={row["payload_bytes"]} '
                         f'wire={row["wire_bytes"]} wait={row["wait_s"]:.3f} recv={row["receive_s"]:.6f}')
    lines += metric_lines(directory)
    lines += [f'完整测试集 n={summary["test_samples"]}; 最终准确率={summary["final_accuracy"]:.2%}',
              '每端20000训练样本；每轮聚合60000样本；测试集未进入训练。']
    return lines


def ring_panel(directory):
    lines, summary = heading(directory, '02 无中心环形')
    sends = [row for p in directory.glob('client*.log') for row in records(p) if row['event'] == 'ring_sent']
    for row in sorted(sends, key=lambda r: (r['round'], r['node'])):
        lines.append(f'round={row["round"]} node{row["node"]} -> node{row["to"]} '
                     f'payload={row["payload_bytes"]} wire={row["wire_bytes"]} send_s={row["duration_s"]:.6f}')
    lines += metric_lines(directory)
    lines += [f'共{len(sends)}次TCP模型传递；训练退出后离线评估={summary["final_accuracy"]:.2%}',
              '这是顺序循环学习，非同步 FedAvg；elapsed 不包含离线评估。']
    return lines


def hierarchy_panel(directory):
    lines, summary = heading(directory, '03 云边端两级聚合')
    for role in ['edge1', 'edge2', 'server']:
        lines.append(f'{role}.log:')
        for row in records(directory / f'{role}.log'):
            if row['event'] == 'aggregated':
                lines.append(f'  r={row["round"]} [{",".join(row["participants"])}] '
                             f'samples={row["samples"]} round_s={row["round_s"]:.3f}')
    lines += [f'1 Cloud + 2 Edge + 6 Client；每端10000条互斥数据',
              f'完整测试集 n={summary["test_samples"]}; 最终准确率={summary["final_accuracy"]:.2%}',
              '云端按各边缘实际样本量加权；通信总量需要同时计入两层。']
    return lines


def fault_panel(directory):
    lines, summary = heading(directory, '04 真实5秒掉队')
    lines.append('client3.log:')
    for row in records(directory / 'client3.log'):
        if row['event'] == 'delay_injected':
            lines.append(f'  {row["time"]} round={row["round"]} delay_injected={row["seconds"]}s')
        if row['event'] == 'disconnected':
            lines.append(f'  {row["time"]} disconnected: {row["reason"]}')
    lines.append('server.log: timeout=3s / min_clients=2')
    for row in records(directory / 'server.log'):
        if row['event'] in ['client_failed', 'client_timeout']:
            lines.append(f'  r={row.get("round")} {row.get("client_id")} {row["event"]}: {row.get("reason", "")}')
        if row['event'] == 'aggregated':
            lines.append(f'  r={row["round"]} accepted=[{",".join(row["participants"])}] '
                         f'n={row["samples"]} round_s={row["round_s"]:.3f}')
    lines += [f'最终准确率={summary["final_accuracy"]:.2%}; 每端仅2000条，为容错演示',
              '剔除慢节点后连续推进三轮；该小样本精度不用于基础达标判定。']
    return lines


def show_panel(index, lines, output, interactive):
    title = TITLES[index-1]
    text = '\n'.join(lines)
    (output / f'screen_{index:02}_{title}.txt').write_text(text+'\n', encoding='utf-8')
    if interactive:
        input(f'第{index}屏运行完成。请把终端调整为至少110列、36行，然后按回车显示。')
        print('\033[2J\033[H', end='')
    print(text, flush=True)
    if interactive:
        print(f'截图建议文件名: 终端截图_{index:02}_{title}.png')
        input('按 Shift+Command+4 空格后点击终端窗口截图；完成后按回车继续。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', action='store_true', help='验证五组运行并写文本记录，不等待截图')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    interactive = not args.batch
    if interactive and not sys.stdin.isatty():
        parser.error('交互模式需要真实终端；自动验证请使用 --batch')
    output = (args.output or ROOT / 'results' / 'terminal_capture' / datetime.now().strftime('%Y%m%d_%H%M%S')).resolve()
    if not output.is_relative_to(ROOT / 'results' / 'terminal_capture'):
        parser.error('截图演示输出必须在 results/terminal_capture 内，避免进入正式统计')
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now().astimezone().isoformat()
    central = launch(output, 'central', [])
    show_panel(1, central_panel(central), output, interactive)
    ring = launch(output, 'ring', ['--topology', 'ring'])
    show_panel(2, ring_panel(ring), output, interactive)
    hierarchy = launch(output, 'hierarchical', ['--topology', 'hierarchical'])
    show_panel(3, hierarchy_panel(hierarchy), output, interactive)
    fault = launch(output, 'straggler', ['--straggler', '--limit', '2000', '--timeout', '3', '--min-clients', '2'])
    show_panel(4, fault_panel(fault), output, interactive)
    inference = output / 'inference.json'
    with (output / 'inference.log').open('w', encoding='utf-8') as log:
        subprocess.run([sys.executable, str(ROOT/'infer.py'), '--model', str(central/'final_model.pt'),
                        '--data', str(ROOT.parent/'test_data.pt'), '--count', '20', '--output', str(inference)],
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    lines = ['TCP 联邦学习真实运行 | 05 最终模型推理', '段泽羽 524030910150 / 葛思 524030910149',
             f'来源: {inference.relative_to(ROOT)}', '固定展示测试集前20条；未按预测结果选择样本。',
             'index  label  prediction  confidence']
    for row in read_json(inference):
        lines.append(f'{row["index"]:5d}  {row["label"]:5d}  {row["prediction"]:10d}  {row["confidence"]:.6f}')
    lines.append(f'完整10000条测试集准确率={read_json(central/"summary.json")["final_accuracy"]:.2%}')
    show_panel(5, lines, output, interactive)
    evidence = sorted([p for p in output.rglob('*') if p.is_file()])
    manifest = {'started': started, 'finished': datetime.now().astimezone().isoformat(),
                'purpose': '截图演示复跑，不纳入23次正式对照统计', 'mode': 'batch' if args.batch else 'interactive',
                'actual_screenshots': '本脚本不采集图片，必须另行人工截取并核对',
                'files': {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest() for p in evidence}}
    (output/'evidence_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'五屏演示完成。原始日志、模型、文本记录和哈希: {output}', flush=True)


if __name__ == '__main__':
    main()
