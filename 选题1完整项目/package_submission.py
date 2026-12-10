"""生成自包含提交包：原始数据+源码+文档+日志；六端shard由源码复现。"""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
import json
from screenshot_evidence import load_reviewed_screenshots
ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT.parent/'选题1提交材料_段泽羽_葛思.zip'
TOP=Path('选题1提交材料')

def main():
    manifest=json.loads((ROOT/'docs/input_manifest.json').read_text())
    reviewed_screenshots=load_reviewed_screenshots(ROOT)
    screenshot_count=sum((ROOT/'docs/figures'/f'终端截图_{i:02}_{name}.png').is_file()
                         for i,name in enumerate(['中心训练','环形拓扑','两级聚合','掉队容错','模型推理'],1))
    count=0
    temporary=OUTPUT.with_suffix('.zip.tmp')
    with ZipFile(temporary,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for name in manifest:
            z.write(ROOT.parent/name,str(TOP/name));count+=1
        for path in sorted(ROOT.rglob('*')):
            if not path.is_file():continue
            rel=path.relative_to(ROOT)
            if any(part in ['.qa','__pycache__','.venv','data'] for part in rel.parts):continue
            if rel.name in ['.python-path','.DS_Store']:continue
            z.write(path,str(TOP/ROOT.name/rel));count+=1
        z.writestr(str(TOP/'先读我.txt'),
            '选题一提交材料\n段泽羽 524030910150，葛思 524030910149\n\n'
            '先查看选题1完整项目/README.md与docs/用户手册.md。\n'
            '报告DOCX、Proposal DOCX和A1海报PDF在docs。\n'
            '本包包含四份原始课程数据，客户端默认仅读各自文件。\n'
            '六客户端shard由prepare_data.py在首次层级运行时生成；划分证据见docs/六端数据划分manifest.json。\n'
            '两人分工建议与截图操作说明在docs；分工不是历史贡献认定。\n'
            '双击终端截图演示.command可逐屏真实运行并暂停；已验证五屏演示。\n'
            f'当前截图图片文件数为{screenshot_count}/5。\n'
            +('五张截图已与对应运行日志核对，映射与SHA-256见docs/terminal_screenshots_manifest.json。\n' if reviewed_screenshots else '截图仍需与原始日志核对。\n')+
            'results/terminal_capture内保存新增演示证据，不混入23次正式对照统计。\n'
            '非PC真实Wi-Fi是可选未实机验证项；自定义Proposal须教师审核。\n')
    with ZipFile(temporary) as z:
        bad=z.testzip();assert bad is None,bad
        assert any(n.endswith('选题1项目报告.docx') for n in z.namelist())
        assert any(n.endswith('test_data.pt') for n in z.namelist())
        assert any(n.endswith('两人分工建议.docx') for n in z.namelist())
        assert any(n.endswith('终端截图演示.command') for n in z.namelist())
        assert any(n.endswith('evidence_manifest.json') for n in z.namelist())
        if reviewed_screenshots:
            for entry in reviewed_screenshots['images']:
                assert hashlib.sha256(z.read(str(TOP/ROOT.name/entry['file']))).hexdigest()==entry['sha256']
    temporary.replace(OUTPUT)
    checksum=hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    OUTPUT.with_suffix('.zip.sha256').write_text(checksum+'  '+OUTPUT.name+'\n')
    print(json.dumps({'path':str(OUTPUT),'files':count+1,'bytes':OUTPUT.stat().st_size,'sha256':checksum},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
