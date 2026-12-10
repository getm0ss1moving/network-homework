"""从原始metrics/JSONL生成可追溯汇总；仅分析完成实验，不纳入archive目录。"""
import csv
import json
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]


def main():
    root=ROOT/'results';records=[]
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not (directory/'summary.json').exists():continue
        summary=json.loads((directory/'summary.json').read_text())
        metrics=json.loads((directory/'metrics.json').read_text());rounds=metrics['rounds']
        config=json.loads((directory/'launch.json').read_text())['config']
        events=[]
        for p in directory.glob('*.log'):events.extend(read_jsonl(p))
        uploads=sum(r.get('upload_wire_bytes',0) for r in rounds)
        downloads=sum(r.get('download_wire_bytes',0) for r in rounds)
        ack=sum(r.get('ack_wire_bytes',0) for r in rounds)
        all_layers=uploads+downloads+ack
        if config['topology']=='hierarchical':
            for row in rounds:
                for node in row['nodes']:
                    e=node['client_metrics']
                    all_layers+=e['upload_wire_bytes']+e['download_wire_bytes']+e['ack_wire_bytes']
        if config['topology']=='ring':
            all_layers=sum(e['wire_bytes'] for e in events if e['event']=='ring_sent')
        first=next((r for r in rounds if r['accuracy']>.85),None)
        cumulative_by_round={};running=0
        for row in rounds:
            cost=row.get('upload_wire_bytes',0)+row.get('download_wire_bytes',0)+row.get('ack_wire_bytes',0)
            if config['topology']=='hierarchical':
                for node in row['nodes']:
                    e=node['client_metrics'];cost+=e['upload_wire_bytes']+e['download_wire_bytes']+e['ack_wire_bytes']
            elif config['topology']=='ring':
                cost=sum(e['wire_bytes'] for e in events if e['event']=='ring_sent' and e['round']==row['round'])
            running+=cost;cumulative_by_round[row['round']]=running
        nodes=[n for row in rounds for n in row.get('nodes',[])]
        record={'experiment':directory.name,'topology':config['topology'],'mode':config['mode'],
                'error_feedback':config['error_feedback'],'seed':config['seed'],
                'bandwidth_mbps':config['bandwidth_mbps'],'limit':config['limit'],
                'rounds':len(rounds),'final_accuracy':rounds[-1]['accuracy'],
                'elapsed_s':rounds[-1]['elapsed_s'],'upload_bytes':uploads,'download_bytes':downloads,
                'ack_bytes':ack,'all_layers_bytes':all_layers,
                'first_target_round':first['round'] if first else None,
                'target_s':first['elapsed_s'] if first else None,
                'target_bytes':cumulative_by_round[first['round']] if first else None,
                'sum_client_encode_s':sum(n['client_metrics'].get('encode_s',0) for n in nodes),
                'sum_server_decode_s':sum(n['receive'].get('decode_s',0) for n in nodes),
                'sum_client_decode_s':sum(n['client_metrics'].get('download_decode_s',0) for n in nodes),
                'json_log_records':len(events),'dropped':sum(len(r.get('dropped',[])) for r in rounds)}
        records.append(record)
    (root/'analysis.json').write_text(json.dumps(records,indent=2,ensure_ascii=False),encoding='utf8')
    with (root/'analysis.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    groups={}
    for record in records:
        if record['topology']=='central' and record['bandwidth_mbps']==0 and record['limit']==0:
            label=record['mode']+('_ef' if record['error_feedback'] else '')
            groups.setdefault(label,[]).append(record)
    aggregate={}
    for label,rows in groups.items():
        aggregate[label]={'seeds':[r['seed'] for r in rows],'n':len(rows)}
        for key in ['final_accuracy','elapsed_s','upload_bytes','all_layers_bytes','target_s','target_bytes',
                    'sum_client_encode_s','sum_server_decode_s','sum_client_decode_s']:
            values=[r[key] for r in rows if r[key] is not None]
            aggregate[label][key+'_mean']=statistics.mean(values)
            aggregate[label][key+'_sd']=statistics.stdev(values) if len(values)>1 else 0
    (root/'aggregate.json').write_text(json.dumps(aggregate,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(aggregate,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
