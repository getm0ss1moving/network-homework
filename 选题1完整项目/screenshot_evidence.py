"""将已经目视审阅的截图绑定到确切运行，检测图片或证据后续被替换。"""
import hashlib
import json
from pathlib import Path

TITLES = ['中心训练', '环形拓扑', '两级聚合', '掉队容错', '模型推理']


def load_reviewed_screenshots(root):
    root = Path(root).resolve()
    path = root / 'docs/terminal_screenshots_manifest.json'
    if not path.exists():
        return None
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('schema_version') != 1 or manifest.get('content_review_passed') is not True:
        raise ValueError('截图清单尚未完成内容审阅')
    entries = manifest['images']
    expected = [f'docs/figures/终端截图_{i:02}_{name}.png' for i, name in enumerate(TITLES, 1)]
    if [entry['file'] for entry in entries] != expected:
        raise ValueError('截图清单必须按顺序完整列出五张图')
    for entry in entries:
        for file_key, hash_key in [('file', 'sha256'), ('screen_text', 'screen_text_sha256')]:
            file = (root / entry[file_key]).resolve()
            if not file.is_relative_to(root):
                raise ValueError('截图证据路径必须位于工程内')
            if hashlib.sha256(file.read_bytes()).hexdigest() != entry[hash_key]:
                raise ValueError(f'{entry[file_key]}已改变，需要重新核对截图清单')
        if not (root / entry['file']).read_bytes().startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError('截图文件不是PNG')
    run = (root / manifest['run_directory']).resolve()
    if not run.is_relative_to(root / 'results/terminal_capture'):
        raise ValueError('截图运行目录必须位于terminal_capture下')
    if hashlib.sha256((run / 'evidence_manifest.json').read_bytes()).hexdigest() != manifest['run_manifest_sha256']:
        raise ValueError('截图对应运行的证据清单已改变')
    return manifest
