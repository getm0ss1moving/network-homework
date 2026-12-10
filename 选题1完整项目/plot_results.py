"""复现图表：需要matplotlib（与训练环境分开也可）。"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'docs'/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'figure.dpi':140,'savefig.dpi':180})
COLORS=['#155e75','#71717a','#e69528','#8c3b73']
LABELS=['FP32 delta','gzip delta','int8 delta','int8 + EF']
NAMES=['baseline','gzip','int8','int8ef']

def save(fig,name):
    fig.tight_layout();fig.savefig(OUT/name,bbox_inches='tight');plt.close(fig)

def main():
    results=ROOT/'results';data={}
    for name in NAMES:
        data[name]=[json.loads((results/f'{name}_s{seed}'/'metrics.json').read_text()) for seed in [42,43,44]]
    for xkey,xlabel,name in [('round','Training round','accuracy_round.png'),
            ('cumulative_wire_bytes','Completed application frames (MiB)','accuracy_bytes.png'),
            ('elapsed_s','Elapsed wall time including evaluation (s)','accuracy_time.png')]:
        fig,ax=plt.subplots(figsize=(7,3.8))
        for label,key,color in zip(LABELS,NAMES,COLORS):
            x=np.array([[r[xkey] for r in d['rounds']] for d in data[key]],float)
            if xkey=='cumulative_wire_bytes':x/=2**20
            y=np.array([[r['accuracy']*100 for r in d['rounds']] for d in data[key]])
            ax.errorbar(x.mean(0),y.mean(0),yerr=y.std(0,ddof=1),marker='o',capsize=3,color=color,label=label)
        ax.axhline(85,color='#aaaaaa',ls='--',label='Course threshold 85%')
        ax.set(xlabel=xlabel,ylabel='Test accuracy (%)',ylim=(83,100));ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2)
        save(fig,name)
    analysis=json.loads((results/'analysis.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for ax,bw in zip(axes,[1,10]):
        rows=[next(r for r in analysis if r['experiment']==f'{n}_bw{bw}_s42') for n in NAMES]
        bars=ax.bar(['FP32','gzip','int8','int8+EF'],[r['elapsed_s'] for r in rows],color=COLORS)
        for bar,row in zip(bars,rows):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.6,f"{row['elapsed_s']:.1f}s\n{row['final_accuracy']*100:.2f}%",ha='center',fontsize=8)
        ax.set(title=f'{bw} Mbps per connection / direction',ylabel='3-round wall time (s)',ylim=(0,max(r['elapsed_s'] for r in rows)*1.25))
        ax.tick_params(axis='x',labelrotation=15);ax.grid(axis='y',alpha=.2)
    save(fig,'network_time.png')
    groups=json.loads((results/'aggregate.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for ax,key,title in [(axes[0],'upload_bytes_mean','Upload frames'),(axes[1],'all_layers_bytes_mean','Upload + FP32 download + ACK')]:
        vals=[groups[k][key]/2**20 for k in ['fp32','gzip','int8','int8_ef']]
        bars=ax.bar(['FP32','gzip','int8','int8+EF'],vals,color=COLORS)
        for bar,v in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,v+.04,f'{v:.2f}',ha='center',fontsize=9)
        ax.set(title=title,ylabel='3-round application frames (MiB)',ylim=(0,max(vals)*1.17));ax.tick_params(axis='x',labelrotation=15)
    save(fig,'communication.png')
    fig,ax=plt.subplots(figsize=(7,3.5));keys=['fp32','gzip','int8','int8_ef'];x=np.arange(4);bottom=np.zeros(4)
    for field,label,color in [('sum_client_encode_s_mean','Client encode + self-check','#155e75'),
          ('sum_server_decode_s_mean','Server upload decode','#e69528'),('sum_client_decode_s_mean','Client download decode','#8c3b73')]:
        v=np.array([groups[k][field] for k in keys]);ax.bar(x,v,bottom=bottom,label=label,color=color);bottom+=v
    ax.set(xticks=x,xticklabels=LABELS,ylabel='Sum across nodes and rounds (s)');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
    save(fig,'codec_cost.png')
    # 简洁结构图，用于报告与poster；仅描述真实实现的进程。
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    def box(ax,x,y,text,w=.24):
        ax.add_patch(FancyBboxPatch((x-w/2,y-.075),w,.15,boxstyle='round,pad=.01',fc='#e8f0f5',ec='#155e75'))
        ax.text(x,y,text,ha='center',va='center',fontsize=8)
    def arrow(ax,a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,color='#64748b'))
    for ax in axes:ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    ax=axes[0];ax.set_title('Central: 4 processes');box(ax,.5,.8,'Server\nTest only')
    for i,x in enumerate([.17,.5,.83]):box(ax,x,.25,f'Client {i+1}\n20,000 samples');arrow(ax,(.5,.71),(x,.34));arrow(ax,(x,.34),(.5,.71))
    ax=axes[1];ax.set_title('Ring: 3 peers, no server')
    pos=[(.5,.8),(.18,.25),(.82,.25)]
    for i,(x,y) in enumerate(pos):box(ax,x,y,f'Client {i+1}')
    arrow(ax,(.45,.71),(.23,.34));arrow(ax,(.32,.25),(.68,.25));arrow(ax,(.77,.34),(.55,.71))
    ax=axes[2];ax.set_title('Hierarchical: 9 processes');box(ax,.5,.85,'Cloud')
    for e,x in enumerate([.25,.75]):
        box(ax,x,.55,f'Edge {e+1}');arrow(ax,(x,.63),(.5,.77))
        for j in range(3):
            cx=x+(j-1)*.14;box(ax,cx,.18,f'C{e*3+j+1}',w=.11);arrow(ax,(cx,.27),(x,.47))
    save(fig,'architecture.png')
    print('生成图表',len(list(OUT.glob('*.png'))))

if __name__=='__main__':main()
