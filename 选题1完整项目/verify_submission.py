"""交付核对：原始输入哈希、23次实验、日志、模型与无损对照。"""
import hashlib
import json
from pathlib import Path
import torch
from common import state_hash,write_json
from screenshot_evidence import load_reviewed_screenshots
ROOT=Path(__file__).resolve().parent

def main():
    manifest=json.loads((ROOT/'docs/input_manifest.json').read_text())
    for name,entry in manifest.items():
        assert hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()==entry['sha256'],name
    assert hashlib.sha256((ROOT/'model.py').read_bytes()).hexdigest()==manifest['model.py']['sha256']
    expected=[f'{m}_s{s}' for s in [42,43,44] for m in ['baseline','gzip','int8','int8ef']]
    expected += [f'{m}_bw{b}_s42' for b in [1,10] for m in ['baseline','gzip','int8','int8ef']]
    expected += ['ring_s42','hierarchical_s42','straggler_s42']
    hashes={};lines=0;details=[]
    for name in expected:
        directory=ROOT/'results'/name
        summary=json.loads((directory/'summary.json').read_text());metrics=json.loads((directory/'metrics.json').read_text())
        assert len(metrics['rounds'])==3,name
        assert metrics['rounds'][-1]['accuracy']==summary['final_accuracy']
        state=torch.load(directory/'final_model.pt',map_location='cpu',weights_only=True)
        hashes[name]=state_hash(state);assert hashes[name]==summary['model_sha256'],name
        for p in directory.glob('*.log'):
            for line in p.read_text().splitlines():
                assert isinstance(json.loads(line),dict);lines+=1
        launch=json.loads((directory/'launch.json').read_text());topology=launch['config']['topology']
        expected_count={'central':4,'ring':3,'hierarchical':9}[topology]
        assert len({p['pid'] for p in launch['processes']})==expected_count
        details.append({'name':name,'final_accuracy':summary['final_accuracy'],'model_hash_verified':True})
    for seed in [42,43,44]:assert hashes[f'baseline_s{seed}']==hashes[f'gzip_s{seed}']
    assert json.loads((ROOT/'results/baseline_s42/summary.json').read_text())['final_accuracy']>.85
    demo=ROOT/'results/terminal_capture/validation_20261115'
    demo_manifest=json.loads((demo/'evidence_manifest.json').read_text())
    for rel,digest in demo_manifest['files'].items():
        assert hashlib.sha256((demo/rel).read_bytes()).hexdigest()==digest,rel
    demo_details=[]
    for name,count in [('central',4),('ring',3),('hierarchical',9),('straggler',4)]:
        launch=json.loads((demo/name/'launch.json').read_text())
        assert len({p['pid'] for p in launch['processes']})==count
        summary=json.loads((demo/name/'summary.json').read_text())
        state=torch.load(demo/name/'final_model.pt',map_location='cpu',weights_only=True)
        assert state_hash(state)==summary['model_sha256']
        assert len(json.loads((demo/name/'metrics.json').read_text())['rounds'])==3
        for logfile in (demo/name).glob('*.log'):
            for line in logfile.read_text().splitlines():assert isinstance(json.loads(line),dict)
        demo_details.append({'name':name,'processes':count,'accuracy':summary['final_accuracy']})
    assert len(json.loads((demo/'inference.json').read_text()))==20
    screenshot_names=[f'终端截图_{i:02}_{name}.png' for i,name in enumerate(['中心训练','环形拓扑','两级聚合','掉队容错','模型推理'],1)]
    images_present=[name for name in screenshot_names if (ROOT/'docs/figures'/name).is_file()]
    reviewed_screenshots=load_reviewed_screenshots(ROOT)
    screenshot_run_details=[]
    screenshot_run_hashes=0
    if reviewed_screenshots:
        captured=ROOT/reviewed_screenshots['run_directory']
        evidence=json.loads((captured/'evidence_manifest.json').read_text())
        assert evidence['mode']=='interactive'
        for rel,digest in evidence['files'].items():
            assert hashlib.sha256((captured/rel).read_bytes()).hexdigest()==digest,rel
        screenshot_run_hashes=len(evidence['files'])
        from terminal_demo import central_panel,ring_panel,hierarchy_panel,fault_panel
        for i,(name,count,title,panel) in enumerate([
            ('central',4,'中心训练',central_panel),('ring',3,'环形拓扑',ring_panel),
            ('hierarchical',9,'两级聚合',hierarchy_panel),('straggler',4,'掉队容错',fault_panel)],1):
            directory=captured/name
            launch=json.loads((directory/'launch.json').read_text())
            assert len({p['pid'] for p in launch['processes']})==count
            summary=json.loads((directory/'summary.json').read_text())
            state=torch.load(directory/'final_model.pt',map_location='cpu',weights_only=True)
            assert state_hash(state)==summary['model_sha256']
            assert len(json.loads((directory/'metrics.json').read_text())['rounds'])==3
            assert '\n'.join(panel(directory))+'\n'==(captured/f'screen_{i:02}_{title}.txt').read_text()
            for logfile in directory.glob('*.log'):
                for line in logfile.read_text().splitlines():assert isinstance(json.loads(line),dict)
            screenshot_run_details.append({'name':name,'processes':count,'accuracy':summary['final_accuracy'],'elapsed_s':summary['elapsed_s']})
        predictions=json.loads((captured/'inference.json').read_text())
        assert len(predictions)==20
        screen=(captured/'screen_05_模型推理.txt').read_text()
        for r in predictions:
            assert f'{r["index"]:5d}  {r["label"]:5d}  {r["prediction"]:10d}  {r["confidence"]:.6f}' in screen
    result={'input_hashes_unchanged':True,'formal_experiments':len(expected),'json_log_records':lines,
            'gzip_fp32_hash_equal_all_three_seeds':True,'details':details,
            'non_pc_wifi':'未实机验证，可选扩展',
            'terminal_demo_evidence':demo_details,'demo_evidence_hashes_verified':len(demo_manifest['files']),
            'actual_terminal_screenshot':{'expected':5,'files_present':images_present,
                'content_review':'已逐张目视核对关键字段，并验证对应运行记录和图片哈希' if reviewed_screenshots else '需人工核对真实窗口与日志',
                'review_manifest':'docs/terminal_screenshots_manifest.json' if reviewed_screenshots else None,
                'run_directory':reviewed_screenshots['run_directory'] if reviewed_screenshots else None,
                'run_evidence_hashes_verified':screenshot_run_hashes,'run_details':screenshot_run_details},
            'division_of_work':'已提供建议，实际贡献由两位据实填写'}
    write_json(ROOT/'results/submission_verification.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='details'},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
