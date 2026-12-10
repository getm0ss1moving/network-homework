"""离线数据准备，不是联邦训练节点。逐份把原训练数据分为两份互斥 shard。"""
import argparse
import hashlib
from pathlib import Path
import torch
from common import load_dataset,write_json,setup


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path(__file__).resolve().parent.parent)
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'data'/'six_clients')
    args=p.parse_args();setup();args.output.mkdir(parents=True,exist_ok=True)
    manifest={'method':'每个原文件按原索引前半/后半互斥切分；无重采样、无重复','shards':[]}
    total=0
    for i in range(1,4):
        source=args.source/f'client{i}_data.pt';ds=load_dataset(source)
        x,y=ds.tensors;bounds=[0,len(ds)//2,len(ds)]
        for part in range(2):
            cid=2*i-1+part;a,b=bounds[part:part+2]
            dst=args.output/f'client{cid}_data.pt'
            torch.save({'images':x[a:b].clone(),'labels':y[a:b].clone()},dst)
            manifest['shards'].append({'client_id':f'client{cid}','source':source.name,
                'start_inclusive':a,'end_exclusive':b,'samples':b-a,
                'label_counts':torch.bincount(y[a:b],minlength=10).tolist(),
                'sha256':hashlib.sha256(dst.read_bytes()).hexdigest()})
            total+=b-a
    assert total==60000
    manifest['total_samples']=total
    write_json(args.output/'manifest.json',manifest)
    print(f'完成6个互斥shard，总计{total}条')


if __name__=='__main__':main()
