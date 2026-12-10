"""一键启动独立进程实验；仅管理进程和日志，不在节点间转交模型。"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def free_ports(count):
    sockets=[]
    try:
        for _ in range(count):
            s=socket.socket();s.bind(('127.0.0.1',0));sockets.append(s)
        return [s.getsockname()[1] for s in sockets]
    finally:
        for s in sockets:s.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--topology',choices=['central','hierarchical','ring'],default='central')
    p.add_argument('--mode',choices=['fp32','gzip','int8'],default='fp32')
    p.add_argument('--error-feedback',action='store_true')
    p.add_argument('--rounds',type=int,default=3);p.add_argument('--epochs',type=int,choices=[1,2],default=1)
    p.add_argument('--batch-size',type=int,default=128);p.add_argument('--lr',type=float,default=.01)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--threads',type=int,default=1)
    p.add_argument('--limit',type=int,default=0);p.add_argument('--device',choices=['cpu','mps','cuda'],default='cpu')
    p.add_argument('--bandwidth-mbps',type=float,default=0.);p.add_argument('--latency-ms',type=float,default=0.)
    p.add_argument('--timeout',type=float,default=120);p.add_argument('--min-clients',type=int)
    p.add_argument('--straggler',action='store_true')
    p.add_argument('--data-dir',type=Path,default=ROOT.parent)
    p.add_argument('--output',type=Path,default=ROOT/'results'/'demo')
    args=p.parse_args()
    if args.rounds<1 or args.limit<0 or args.timeout<=0: p.error('rounds/timeout需为正数，limit非负')
    expected=2 if args.topology=='hierarchical' else 3
    if args.min_clients is not None and not 1<=args.min_clients<=expected:p.error('min-clients须在1和预期节点数之间')
    if args.topology!='central' and args.straggler:p.error('straggler演示使用central拓扑')
    if args.topology=='ring' and (args.mode!='fp32' or args.error_feedback or args.bandwidth_mbps or args.latency_ms):
        p.error('ring当前只支持无节流FP32；压缩对比请使用central')
    output=args.output.resolve()
    if (output/'launch.json').exists():p.error('输出目录已有实验，使用新路径避免覆盖证据')
    output.mkdir(parents=True,exist_ok=True)
    data=args.data_dir.resolve();ports=free_ports(3)
    children=[];logs=[]
    def spawn(name,script,argv):
        path=output/f'{name}.log';handle=path.open('w',encoding='utf8');logs.append(handle)
        command=[sys.executable,'-u',str(ROOT/script),*map(str,argv)]
        proc=subprocess.Popen(command,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,
                              env={**os.environ,'OMP_NUM_THREADS':str(args.threads),'PYTHONUNBUFFERED':'1'})
        children.append((name,proc,command));print(f'启动 {name} PID={proc.pid} 日志={path}',flush=True)
    hyper=['--rounds',args.rounds,'--epochs',args.epochs,'--batch-size',args.batch_size,
           '--lr',args.lr,'--seed',args.seed,'--threads',args.threads]
    net=['--bandwidth-mbps',args.bandwidth_mbps,'--latency-ms',args.latency_ms]
    try:
        if args.topology=='ring':
            for i in range(1,4):
                spawn(f'client{i}','ring.py',['--node',i,'--port',ports[i-1],'--next-port',ports[i%3],
                     '--data',data/f'client{i}_data.pt','--output',output,*hyper,'--limit',args.limit,'--device',args.device])
        else:
            ids='client1,client2,client3' if args.topology=='central' else 'edge1,edge2'
            server_args=['--port',ports[0],'--clients',ids,'--test-data',data/'test_data.pt',
                         '--output',output,*hyper,*net,'--mode',args.mode,'--timeout',args.timeout]
            if args.error_feedback:server_args+=['--error-feedback']
            if args.min_clients is not None:server_args+=['--min-clients',args.min_clients]
            spawn('server','server.py',server_args)
            if args.topology=='hierarchical':
                shards=ROOT/'data'/'six_clients'
                if not (shards/'manifest.json').exists():
                    subprocess.run([sys.executable,str(ROOT/'prepare_data.py'),'--source',str(data),'--output',str(shards)],check=True)
                for e in (1,2):
                    ids=','.join(f'client{i}' for i in range((e-1)*3+1,e*3+1))
                    spawn(f'edge{e}','edge.py',['--edge-id',f'edge{e}','--port',ports[e],
                          '--cloud-port',ports[0],'--clients',ids,*net])
            for i in range(1,4 if args.topology=='central' else 7):
                port=ports[0] if args.topology=='central' else ports[1 if i<=3 else 2]
                local=data if args.topology=='central' else ROOT/'data'/'six_clients'
                argv=['--port',port,'--client-id',f'client{i}','--data',local/f'client{i}_data.pt',
                      '--limit',args.limit,'--threads',args.threads,'--device',args.device,*net]
                if args.straggler and i==3:argv+=['--delay-seconds',5,'--delay-round',1]
                spawn(f'client{i}','client.py',argv)
        record={'python':sys.executable,'config':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                'ports':ports,'processes':[{'name':n,'pid':p.pid,'command':c} for n,p,c in children]}
        (output/'launch.json').write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding='utf8')
        deadline=time.monotonic()+max(600,args.rounds*args.timeout*2)
        while any(proc.poll() is None for _,proc,_ in children):
            failed=[(n,proc.returncode) for n,proc,_ in children if proc.poll() not in (None,0)]
            if failed:raise RuntimeError(f'节点异常退出：{failed}；见对应日志')
            if time.monotonic()>deadline:raise TimeoutError('实验总时限到达')
            time.sleep(.25)
        failed=[(n,pr.returncode) for n,pr,_ in children if pr.returncode]
        if failed:raise RuntimeError(str(failed))
        if args.topology=='ring':
            # 所有训练节点退出后离线评估导出产物；不参与模型传递和训练。
            import torch
            from common import setup,load_dataset,evaluate,write_json,state_hash
            setup(args.seed,args.threads);test=load_dataset(data/'test_data.pt')
            rows=json.loads((output/'ring_timing.json').read_text())
            for row in rows:
                state=torch.load(output/f"round_{row['round']}.pt",weights_only=True)
                row.update(evaluate(state,test))
            torch.save(state,output/'final_model.pt')
            write_json(output/'metrics.json',{'config':record['config'],'rounds':rows})
            write_json(output/'summary.json',{'final_accuracy':rows[-1]['accuracy'],'rounds':len(rows),
                       'elapsed_s':rows[-1]['elapsed_s'],'model_sha256':state_hash(state),'test_samples':len(test)})
        print((output/'summary.json').read_text(encoding='utf8'),flush=True)
    finally:
        for _,proc,_ in children:
            if proc.poll() is None:proc.terminate()
        for _,proc,_ in children:
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        for handle in logs:handle.close()


if __name__=='__main__':main()
