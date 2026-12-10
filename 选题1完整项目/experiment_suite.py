"""预先固定的配对实验矩阵。不会根据测试集分数选择参数或种子。"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--group',choices=['compression','network','topologies'],default='compression')
    a=p.parse_args()
    plans=[]
    if a.group=='compression':
        for seed in [42,43,44]:
            for mode,ef,label in [('fp32',False,'baseline'),('gzip',False,'gzip'),('int8',False,'int8'),('int8',True,'int8ef')]:
                plans.append((f'{label}_s{seed}',['--seed',seed,'--mode',mode]+(['--error-feedback'] if ef else [])))
    elif a.group=='network':
        for bandwidth in [1,10]:
            for mode,ef,label in [('fp32',False,'baseline'),('gzip',False,'gzip'),('int8',False,'int8'),('int8',True,'int8ef')]:
                plans.append((f'{label}_bw{bandwidth}_s42',['--seed',42,'--mode',mode,'--bandwidth-mbps',bandwidth]+(['--error-feedback'] if ef else [])))
    else:
        plans=[('ring_s42',['--topology','ring']),('hierarchical_s42',['--topology','hierarchical']),
               ('straggler_s42',['--straggler','--limit',2000,'--timeout',3,'--min-clients',2])]
    for name,args in plans:
        target=ROOT/'results'/name
        if (target/'summary.json').exists():
            print('保留已完成实验',name,flush=True);continue
        command=[sys.executable,str(ROOT/'run.py'),'--rounds','3','--output',str(target),*map(str,args)]
        print('运行',name,flush=True)
        subprocess.run(command,cwd=ROOT,check=True)

if __name__=='__main__':main()
