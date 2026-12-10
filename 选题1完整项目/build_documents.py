"""根据真实实验汇总生成报告、Proposal与A1海报。请先运行analyze_results和plot_results。"""
import json
import statistics
import sys
from pathlib import Path
from docx import Document
from font_embed import embed_font
from team_plan import append_team_plan
from screenshot_evidence import load_reviewed_screenshots
from docx.shared import Cm,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor,white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph

ROOT=Path(__file__).resolve().parent;D=ROOT/'docs';F=D/'figures';R=ROOT/'results'
TEAM='段泽羽 524030910150    葛思 524030910149'
refs=[('课程作业要求','../../计算机网络大作业_2026-2027-1.docx'),
('McMahan et al. Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS 2017.','https://proceedings.mlr.press/v54/mcmahan17a.html'),
('Karimireddy et al. Error Feedback Fixes SignSGD and other Gradient Compression Schemes. ICML 2019.','https://proceedings.mlr.press/v97/karimireddy19a.html'),
('PyTorch torch.load 与 weights_only 文档','https://docs.pytorch.org/docs/stable/generated/torch.load')]

class Writer:
    def __init__(self,title):
        self.doc=Document();self.md=['# '+title];self.title=title
        sec=self.doc.sections[0];sec.top_margin=Cm(1.7);sec.bottom_margin=Cm(1.6);sec.left_margin=Cm(2);sec.right_margin=Cm(2)
        sec.page_width=Cm(21);sec.page_height=Cm(29.7)
        for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Caption']:
            st=self.doc.styles[name];st.font.name='Arial Unicode MS';st.font.color.rgb=RGBColor(0,0,0)
            st._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Arial Unicode MS')
        normal=self.doc.styles['Normal'];normal.font.size=Pt(10.5);normal.paragraph_format.line_spacing=1.15
        normal.paragraph_format.space_after=Pt(6)
        for name,size in [('Title',22),('Heading 1',15),('Heading 2',12)]:self.doc.styles[name].font.size=Pt(size)
        for st in self.doc.styles:
            for border in st.element.xpath('.//w:pBdr'):border.getparent().remove(border)
        footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
        field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
        self.doc.add_paragraph(title,'Title');self.p(TEAM)
    def h(self,text,level=1):self.doc.add_heading(text,level);self.md.append('\n'+'#'*(level+1)+' '+text)
    def p(self,text):self.doc.add_paragraph(text);self.md.append(text)
    def table(self,headers,rows,widths=None):
        t=self.doc.add_table(rows=1, cols=len(headers));t.autofit=False
        if widths:
            for col,width in zip(t.columns,widths):col.width=Cm(width)
        for i,h in enumerate(headers):t.rows[0].cells[i].text=str(h)
        for values in rows:
            cells=t.add_row().cells
            for cell,value in zip(cells,values):cell.text=str(value)
        for ri,row in enumerate(t.rows):
            for ci,cell in enumerate(row.cells):
                if widths:cell.width=Cm(widths[ci])
                tcpr=cell._tc.get_or_add_tcPr();borders=OxmlElement('w:tcBorders')
                for edge in ['top','left','bottom','right']:
                    el=OxmlElement('w:'+edge);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'D9D9D9');borders.append(el)
                tcpr.append(borders)
                if ri==0 or ri%2==0:
                    shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'DCE8EE' if ri==0 else 'F4F6F8');tcpr.append(shade)
                for p in cell.paragraphs:
                    p.paragraph_format.space_after=Pt(4);p.paragraph_format.space_before=Pt(4);p.paragraph_format.line_spacing=1.05
                    for run in p.runs:run.font.size=Pt(9);run.bold=(ri==0)
        repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
        self.md.append('\n'.join(['| '+' | '.join(map(str,headers))+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,row))+' |' for row in rows]))
    def fig(self,name,caption,width=16.7):
        p=self.doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(F/name),width=Cm(width))
        self.doc.add_paragraph(caption,'Caption');self.md.append(f'![{caption}](figures/{name})')
    def page(self):self.doc.add_page_break()
    def save(self,name):
        self.doc.save(D/(name+'.docx'));embed_font(D/(name+'.docx'));(D/(name+'.md')).write_text('\n\n'.join(self.md),encoding='utf8')


def main():
    analysis=json.loads((R/'analysis.json').read_text());agg=json.loads((R/'aggregate.json').read_text())
    by={r['experiment']:r for r in analysis};baseline=by['baseline_s42'];netbase=by['baseline_bw1_s42'];netef=by['int8ef_bw1_s42']
    upsave=1-agg['int8_ef']['upload_bytes_mean']/agg['fp32']['upload_bytes_mean']
    totalsave=1-agg['int8_ef']['all_layers_bytes_mean']/agg['fp32']['all_layers_bytes_mean']
    timesave=1-netef['elapsed_s']/netbase['elapsed_s']
    keys=['fp32','gzip','int8','int8_ef'];labels=['FP32增量','gzip增量','int8增量','int8加误差反馈']
    rows=[[label,f"{agg[k]['final_accuracy_mean']*100:.3f} ± {agg[k]['final_accuracy_sd']*100:.3f}",
           f"{agg[k]['upload_bytes_mean']/2**20:.3f}",f"{agg[k]['all_layers_bytes_mean']/2**20:.3f}",
           f"{agg[k]['elapsed_s_mean']:.2f} ± {agg[k]['elapsed_s_sd']:.2f}"] for k,label in zip(keys,labels)]
    w=Writer('基于TCP通信的联邦学习系统实验报告')
    w.p('计算机网络课程大作业 选题一    实验日期 2026年11月15日')
    w.h('摘要')
    w.p(f'系统采用原生Python Socket实现中心式联邦训练、无中心环形训练和云边端两级聚合，保留课程CNN与原始数据。基础四进程实验使用全部60,000训练样本，在10,000条测试样本上达到{baseline["final_accuracy"]*100:.2f}%准确率。自定义实验比较FP32、gzip、int8及int8加误差反馈的模型增量上传。三种子均值显示，int8加误差反馈减少上传完整帧字节约{upsave*100:.2f}%，计入统一FP32下行与ACK后减少约{totalsave*100:.2f}%。1Mbps应用层限速下的三轮实测耗时减少{timesave*100:.2f}%。这些结果说明压缩收益需要结合上下行和链路条件评价。')
    w.table(['项目','完成状态'],[['基础功能','四独立进程、精确分帧、并发通信、加权聚合、准确率达标'],['扩展实现','环形三节点；1云2边6端；5秒掉队及绝对轮次deadline'],['自定义问题','压缩与误差反馈联合精度、时间和通信成本对照，已实现并实测'],['可选实机项','非PC真实Wi-Fi尚未验证，不计作已完成；不影响基础实验']],[3.2,13.5])
    w.fig('architecture.png','图1 三种真实进程拓扑。环形评估在训练全部退出后离线执行。')
    w.p('评分对应：基础占75%，扩展累计25分封顶。环形15分、两级聚合15分、掉队10分是课程列出的扩展标称分值；实际分数取决于验收。自定义问题Proposal申请25分评估，须教师或助教审定，不能将扩展项分数直接相加。')
    w.page();w.h('一 进程架构与TCP应用层协议')
    w.p('中心模式由Server和三个Client独立进程组成。Server注册各节点、广播同一全局模型，再由线程池并发等待三个更新。Client收到模型后仅加载本地数据训练1个epoch，再发送增量。所有参数传递都经过TCP；本地checkpoint只作实验产物与离线推理使用。')
    w.table(['字段','长度与作用'],[['Body长度','8字节，无符号大端整数 !Q；不含这8字节本身'],['JSON长度','4字节，无符号大端整数 !I'],['JSON envelope','magic、version、meta、payload_bytes、payload_sha256'],['meta','消息类型、client_id、round、base_hash、samples、codec及训练配置/指标'],['Payload','张量描述JSON与连续小端张量字节，或其gzip压缩形式']],[3.3,13.4])
    w.p('TCP是有序可靠字节流，不保留应用消息边界。recv(1024)只是单次最多读取1024字节，1024并不是TCP容量上限；长度头本身也可能碎片化。recv_exact在长度头、JSON和Payload各阶段循环读取，收到空字节即视为连接提前关闭。发送使用sendall，连续两帧也能按长度独立拆解。')
    w.p('接收前检查Body不超过16MiB、JSON不超过1MiB；解压输出也受16MiB限制，防止损坏或异常包无限占内存。SHA-256校验Payload完整性，张量解码核对键、shape、dtype、offset与字节数，并拒绝NaN/Inf。网络端不执行pickle。SHA-256是完整性检查，不是节点身份认证或加密。')
    w.h('消息顺序',2)
    w.p('HELLO → WELCOME → [TRAIN → UPDATE → ACK] × 轮数 → STOP。TRAIN携带轮次和基模型摘要；UPDATE必须具有相同round、base_hash和注册身份。Server聚合成功后才发送accepted=True的ACK。超时连接直接关闭，避免半帧残留被下一轮当成新消息。当前运行不接纳重连成员。')
    w.h('日志和计时边界',2)
    w.p('wait_s记录从进入接收到首字节的时间，包含本地训练与排队；receive_s记录首字节到完整接收及校验结束。duration_s在发送端包含序列化封包、本地写入和节流等待，并不等价于对端接收完成时延。接收解码单独记录decode_s，客户端另记录download_decode_s和train_s。日志用线程锁保证每行一个JSON对象。')
    w.page();w.h('二 数据使用与聚合算法')
    w.p('课程提供三份训练文件，每份20,000张1×28×28图像和标签；独立测试集10,000条。图像为float32，范围约−0.4242至2.8215，已经预处理。模型为原model.py，包含206,922个参数，FP32裸张量827,688字节；本实现FP32参数Payload为828,540字节，协议Envelope还需另计。原始文件SHA-256记录在input_manifest.json。')
    audit=json.loads((R/'data_audit.json').read_text())
    w.table(['文件','样本数','每类最少','每类最多'],[[name,v['images_shape'][0],min(v['label_counts']),max(v['label_counts'])] for name,v in audit.items()],[6,3,3.8,3.9])
    w.p('三份客户端数据均覆盖0–9十类且类别数量相近，当前实验不支持关于严重Non-IID场景的结论。Client入口校验client_id与数据文件名一致，只调用一次本地数据加载；Server加载测试集用于评估。两级拓扑的六份10,000条shard在训练前离线生成，原索引前半与后半互斥，总样本数仍为60,000。')
    w.h('样本量加权与两级等价性',2)
    w.p('第t轮参与集合为S，客户端k有n_k条实际训练样本。本地模型w_k经增量编码后重构，Server按 w_(t+1) = Σ[k∈S] n_k / (Σ[j∈S]n_j) × w_k 聚合。掉队节点不进入分母；零更新或不足quorum时保留旧模型，记录round_skipped，不对空集合求平均。')
    w.p('Edge先按其三个端的样本量计算局部模型，再向Cloud声明实际贡献样本总数。Cloud以该总数加权两边模型。在相同初始模型、相同局部训练且无量化误差时，两级加权与对六端直接加权在代数上等价；不能简单把两边等权而忽略贡献数。')
    w.h('数据边界的实际含义',2)
    w.p('本机多进程代码只打开各自分配的数据文件，运行日志记录路径；这不是操作系统文件权限沙箱。若需要更严格隔离，应在不同设备、账号或容器挂载中分别放置数据。模型更新也可能携带信息，当前系统未实现安全聚合、差分隐私或TLS，不以“原始数据不上传”推导强隐私保证。')
    w.page();w.h('三 学生自定义问题与实现')
    w.p('研究问题：在本地训练配置和模型固定的条件下，上传增量的无损压缩、8bit量化和误差反馈，能否减少达到85%准确率的通信量与实际等待时间？压缩CPU开销会在哪些链路条件下抵消收益？')
    w.table(['方法','上传对象','是否有损','反馈状态'],[['FP32','local − global的32位增量','否','无'],['gzip','同一FP32增量结构的gzip流','否','无'],['int8','逐张量对称8bit增量','是','无'],['int8加EF','本轮增量加历史残差后量化','是','每客户端残差；ACK后提交']],[3.1,7,2.1,4.5])
    w.p('逐张量量化：s=max|u|/127，q=clip(round(u/s),−127,127)，重构值为q×s。全零张量单独令s=0。增量为Δ_t=w_local−w_global；EF使用u_t=Δ_t+e_t，再将e_(t+1)=u_t−dequant(q_t)作为候选残差。成功ACK后才提交该候选；拒收或断开则不提交。')
    w.p('闭环包括客户端增量形成、残差补偿、压缩、服务端重构与聚合、成功ACK和客户端残差更新。数据划分、CNN结构、测试集和训练超参数不在这个反馈环内。残差是本地未被传达的数值误差，不是全局准确率反馈，也不需要把客户端样本传回Server。')
    w.p('四组使用相同增量表示，下行统一为FP32；因此比较的是上传编码机制，不把“模型变增量”的表示变化混入压缩归因。FP32和gzip结果相同是无损一致性证据；int8与EF的精度差异需要重复实验，而不能预先规定EF一定更好。')
    w.h('已有方法与本项目贡献',2)
    w.p('FedAvg采用McMahan等工作的局部训练与模型平均思想[2]；误差反馈参考Karimireddy等对压缩误差补偿的研究[3]。本项目没有声称发明int8或EF，也不把该论文的理论保证直接移植成当前非凸联邦任务保证。贡献在于将压缩机制接入可确认的TCP状态机，并在同一数据、优化器和网络口径下完成可复现实验。')
    w.page();w.h('四 实验设置与三种子对照')
    w.p('硬件为macOS ARM64、10逻辑核、16GB内存；Python3.12.14、PyTorch2.8.0、NumPy1.26.4。各进程统一CPU单线程。固定3轮、每轮1epoch、batch128、SGD学习率0.01、momentum0.9；每轮重置优化器。固定种子42、43、44，使用相同初始化及按轮次/客户端确定的随机种子。各模式全部运行完整训练数据，测试集未进入训练。')
    w.p('主实验12次独立运行。另在每连接每方向1Mbps和10Mbps条件下各运行四种模式，均为seed42，共8次；加环形、层级、掉队3次，共23次正式实验。限速用应用层分块pacing实现，没有把本地环回结果说成真实Wi-Fi。未依据测试集调参或挑选最佳种子；报告最终第3轮与全部配对种子。')
    w.table(['上传方法','准确率 均值±SD %','上传 MiB','双向与ACK MiB','总耗时 均值±SD s'],rows,[3.1,4.1,2.5,3.5,3.5])
    w.fig('accuracy_round.png','图2 三个共同种子的均值和样本标准差，误差棒不代表置信区间。')
    w.p('准确率定义为10,000条测试样本中预测正确的比例。各方法第一轮均已超过85%，所以达标成本在这里主要体现单轮通信和时间差异，并不能证明少用了训练轮数。总耗时从节点注册齐备后计到评估结束，包含逐轮测试开销，不包括Python进程启动与数据加载。')
    w.page();w.h('五 通信成本与链路速度')
    w.fig('communication.png','图3 三轮累计完整应用层帧。左为上传，右计入统一FP32下行与ACK。')
    w.p(f'int8加EF相对FP32的平均上传节省为{upsave*100:.2f}%，双向模型帧与ACK节省为{totalsave*100:.2f}%。后者才是此下行策略下可归因的总体通信节省。该口径计入固定长度头、Envelope、张量元数据和所有完整发送/收到的帧，包括最终被拒绝的完整帧；不计注册、结束控制帧、断线残缺帧、TCP/IP头与重传。')
    w.fig('network_time.png','图4 人工限速的实际TCP实验。每个带宽点为单种子，柱顶同时列出最终精度。')
    w.p(f'1Mbps下，FP32三轮耗时{netbase["elapsed_s"]:.2f}秒，int8加EF为{netef["elapsed_s"]:.2f}秒，减少{timesave*100:.2f}%。这是应用层限速、独立连接带宽条件下的观察，不是共享无线信道的实测。高带宽或环回场景下训练与编码CPU开销占比上升，压缩率不能自动推出同等比例的加速。')
    w.page();w.h('六 编解码代价与拓扑扩展')
    w.fig('codec_cost.png','图5 各节点各轮编解码耗时之和。并发CPU时间不可与墙钟时间直接相加。')
    w.p('encode_s包含验证、CPU规范化、编码及发送端自检重构；Server的decode_s和Client的download_decode_s为接收端实际解码。gzip依靠数值字节冗余压缩，模型浮点增量通常不能像纯文本那样高度压缩；是否值得使用必须同时看CPU时间与链路节省。')
    topo=[]
    for name,label in [('ring_s42','无中心环形'),('hierarchical_s42','两级聚合'),('straggler_s42','5秒掉队演示')]:
        r=by[name];topo.append([label,f"{r['final_accuracy']*100:.2f}%",f"{r['elapsed_s']:.2f}",f"{r['all_layers_bytes']/2**20:.3f}",r['dropped']])
    w.table(['模式','最终准确率','耗时 s','各层完整帧 MiB','掉队数'],topo,[4,3.2,2.5,4,3])
    w.p('环形模式三圈分别按Client1→Client2→Client3→Client1顺序传递并继续训练。它是顺序循环学习，不是同步FedAvg或Ring-AllReduce；尽管每圈处理的样本总数相同，参数更新顺序不同，表中不能直接推导哪种拓扑在一般问题上更优。环形准确率是在所有训练进程结束后离线评估导出模型所得，耗时列不包括离线测试。')
    w.p('层级模式的总通信列同时计入Cloud↔Edge和Edge↔Client两层，避免只统计云侧而夸大节省。九进程均通过TCP，边缘不加载训练/测试数据。当前每个云轮只有一次边缘聚合，所以实现了层级架构，但没有声称多次边缘局部轮数带来的云流量优化。')
    w.page();w.h('七 故障验证与可复现证据')
    w.p('故障实验使Client3在首轮收到模型后执行真实time.sleep(5)。每客户端使用2000条本地样本，Server的绝对轮次deadline为3秒，quorum为2。超时后关闭Client3连接，后续仅用Client1和Client2。该实验是容错演示，不与完整60000样本的精度主实验混为同一训练预算。')
    fault=json.loads((R/'straggler_s42'/'metrics.json').read_text())['rounds']
    w.table(['轮次','参与节点','本轮样本','聚合阶段耗时 s','准确率 %'],[[r['round'],','.join(r['participants']),r['samples'],f"{r['round_s']:.3f}",f"{r['accuracy']*100:.2f}"] for r in fault],[1.5,6,2.6,3.6,3])
    w.p('自动测试共34项通过：长度头和Payload碎片、多帧合并、EOF、超时、超长、损坏SHA-256、gzip解压上限、非有限数值、模板不符、加权聚合、两级权重等价、数据路径隔离、错轮、零更新、quorum不足和残差候选不提前提交。独立QA还用真实localhost TCP验证错基模型、错身份、迟到更新与连续两轮，确认迟到值不污染聚合。')
    if (F/'network_logs.png').exists():w.fig('network_logs.png','图6 实际JSONL日志排版图，非终端截图；保留原始字段与来源路径。')
    w.p('主要证据目录：results/各实验/launch.json记录PID、端口与完整命令；各节点.log为原始日志；metrics.json保存逐轮模型哈希、精度和通信统计；final_model.pt可独立复算；analysis.csv和aggregate.json由脚本生成。修复前实验保留在archive_pre_qa，不进入正式图表。原始输入哈希、测试输出和环境信息均随包提供。')
    w.page();w.h('八 使用与现场展示')
    w.p('本机使用 ./run.sh --rounds 3 --output results/my_demo 即可启动四个独立进程；其他电脑建立虚拟环境后使用 python run.py。训练和推理命令、手动四终端启动、九进程启动、故障注入、限速参数及排错详见用户手册。为保留证据，启动器拒绝复用已有实验输出目录。')
    w.p('推理命令：python infer.py --model results/baseline_s42/final_model.pt --data ../test_data.pt --count 20。显示真值、预测和置信度；这20个例子只用于演示，正式准确率使用完整10000条测试集。')
    if (F/'prediction_grid.png').exists():w.fig('prediction_grid.png','图7 最终基线模型对测试集前20个固定样本的推理，未按预测结果挑选样本。')
    w.h('结论与边界',2)
    w.p('系统完成课程基础链路并达到精度指标，环形、层级和掉队扩展都有实际运行证据。量化显著降低上传字节，在慢速链路下可转化为更短时间；EF并未在当前8bit、三轮、近均衡数据条件下呈现一致的精度优势，因此不宣称普遍优于无EF。尚未覆盖真实Wi-Fi、多设备异构算力、严重Non-IID、长轮次收敛、共享信道争用及断点重连。')
    w.h('参考资料与组内核对',2)
    for i,(title,url) in enumerate(refs,1):w.p(f'[{i}] {title}  {url}')
    w.p('课程文件规定自定义问题需提交Proposal并经教师/助教审核；本文提供可审核成果，不代表已获认可。下一节列出两人技术分工、交叉复核和答辩安排建议，实际贡献由双方依据执行记录填写。')
    w.page();append_team_plan(w)
    append_terminal_evidence(w)
    w.save('选题1项目报告')
    team=Writer('选题一两人分工与联合验收建议')
    append_team_plan(team,detailed=True)
    team.save('两人分工建议')
    if '--report-only' in sys.argv:return

    p=Writer('受限带宽下联邦模型压缩的代价收益研究方案')
    p.p('学生自定义开放性问题 Proposal    申请评估分值 25分    选题一')
    p.h('问题与意义')
    p.p('同一个联邦学习系统中，参数压缩比更高，是否就一定更快达到目标精度？该问题直接对应网络课程的通信效率：数值压缩会减少上行流量，却增加CPU代价；如果下行保持原精度，上传节省也不会等比例转化成双向节省。我们以达到85%测试准确率的字节数和墙钟时间为主指标，联合考察最终精度。')
    p.h('技术路线与实现范围')
    p.p('在课程CNN与三份本地数据不变的前提下，对同一模型增量实现FP32、gzip、int8和int8加EF。协议统一使用8字节长度、JSON元信息、Payload及摘要校验。压缩更新绑定client_id、round和基模型hash；只有成功聚合ACK才提交EF残差。代码入口为codec.py、transport.py、client.py与federation.py。')
    p.table(['可审核贡献','与普通gzip功能演示的区别'],[['可靠TCP状态机','覆盖半帧、错轮、过期更新、解压限制与ACK提交语义'],['配对实验设计','三个共同随机种子、固定训练预算、完整测试集；不挑最高分'],['网络成本口径','上传、下行、ACK与完整拒收帧计数；区分TCP/IP及残缺帧'],['链路与CPU联合评估','无节流、1Mbps、10Mbps；准确率、达标字节、时间及编解码代价'],['可追溯交付','原始日志、PID/端口、最终模型、图表脚本、测试和现场Demo']],[4.2,12.5])
    p.h('建议评价规则与本次配置')
    p.p('固定3轮、每轮1epoch、batch128、SGD lr0.01/momentum0.9，下行统一FP32。FP32和gzip必须数值一致；建议审核时将int8最终精度相对FP32下降不超过1个百分点作为工程容忍线，而非论文标准；该建议不用于筛选本次结果。对照报告全部42/43/44三种子；网络限速采用seed42，明确为单种子链路观察。即使EF无收益，也保留结果并解释适用条件。')
    p.page();p.h('已完成的验证证据')
    p.p(f'当前已完成23次正式实验及34项自动测试。基础seed42达到{baseline["final_accuracy"]*100:.2f}%；int8加EF三种子平均上传帧减少{upsave*100:.2f}%，双向模型与ACK减少{totalsave*100:.2f}%；1Mbps下三轮耗时从{netbase["elapsed_s"]:.2f}秒降至{netef["elapsed_s"]:.2f}秒。具体原始证据与均值/标准差见项目报告和analysis.csv。以上为实际数据，不是预期收益。')
    p.p('该方案并不把通用量化或误差反馈声称为原创算法；新意和工作量主要在网络状态机、可确认的误差反馈、严谨通信口径和可复现实证。当前实验没有证明EF稳定提升准确率，也未证明跨设备或严重Non-IID条件下具有相同收益。')
    p.h('建议评估维度')
    p.table(['维度','建议分值','可验收产物'],[['协议与通信正确性','6','分帧、限长、完整性、错轮及ACK测试'],['压缩与残差闭环','6','四模式切换、量化误差和残差提交测试'],['实验设计与指标','8','三种子及链路对照，精度/字节/时间图表'],['复现与展示','5','完整代码、原始记录、模型、Poster与Demo']],[5,2.5,9.2])
    p.p('上述25分只是Proposal申请建议，不是课程已批准评分细则。课程扩展部分最多计25分，环形、掉队和自定义成果不会无限叠加；最终项目归类与分值由教师/助教审核。请在课程允许的Proposal流程中提交；当前文档不代表已完成期中审核。')
    p.h('可进一步深化的问题')
    p.p('若教师希望增加开放性，可在现有基线后追加“根据历史吞吐和量化误差预算选择编码方式”研究。可先在候选编码上测encode_s、encoded_bytes与相对误差，估计编码加传输成本，再用独立链路配置验证策略。此项仅为后续方案，当前项目未实现，不将其列入已完成贡献或得分。')
    p.h('参考依据')
    for title,url in refs[1:3]:p.p(title+' '+url)
    p.save('学生自定义问题Proposal')
    make_poster(by,agg,upsave,totalsave,timesave)


def append_terminal_evidence(w):
    reviewed=load_reviewed_screenshots(ROOT)
    if reviewed is None:
        raise ValueError('正式报告附录需要五张已核对截图及terminal_screenshots_manifest.json')
    run=ROOT/reviewed['run_directory']
    scenes=['central','ring','hierarchical','straggler']
    summaries={name:json.loads((run/name/'summary.json').read_text()) for name in scenes}
    metrics={name:json.loads((run/name/'metrics.json').read_text()) for name in scenes}
    launches={name:json.loads((run/name/'launch.json').read_text()) for name in scenes}
    inference=json.loads((run/'inference.json').read_text())
    accuracies=lambda name:'、'.join(f'{r["accuracy"]:.2%}' for r in metrics[name]['rounds'])
    pid_line=lambda name:'；'.join(f'{p["name"]}={p["pid"]}' for p in launches[name]['processes'])
    w.page();w.h('附录 A 终端运行结果与截图证据')
    w.p(f'本附录记录2026年11月15日完成的本机TCP复跑，运行编号为{run.name}。中心训练、环形传递、两级聚合、掉队容错及模型推理五张截图均已归档，并与同次运行的原始日志核对。结果支持基础训练、拓扑扩展和超时后继续训练三类功能的验收。')
    w.p('本次统一使用seed=42、FP32传输、3轮训练、每轮1个epoch。中心、环形与层级场景使用全部60,000条训练数据；掉队场景每端限制2,000条。进程通过127.0.0.1上的TCP连接通信，属于单机多进程实验。')
    w.h('运行结果汇总',2)
    labels=['中心训练','环形训练','两级聚合','掉队演示']
    rows=[[label,len(launches[name]['processes']),f'{summaries[name]["final_accuracy"]:.2%}',f'{summaries[name]["elapsed_s"]:.2f}'] for name,label in zip(scenes,labels)]
    w.table(['场景','独立进程数','测试准确率','耗时 s'],rows,[4.6,3.6,4.6,3.9])
    w.p('表中准确率均使用完整10,000条测试集计算。掉队行采用较小的训练集，仅用于验证容错行为；环形耗时不含训练进程退出后的离线评估。正文的23次对照实验与本次截图复跑分别保留，耗时存在运行间波动，统计结果未混合。')
    w.h('截图索引与验证内容',2)
    w.table(['图号','验证内容','观察结果'],[
        ['A1','中心训练与通信记录','四进程完成三轮，记录Payload、整帧字节和收发耗时'],
        ['A2','无中心环形传递','三节点沿1→2→3→1传递，三圈共九次发送'],
        ['A3','云边端两级聚合','九进程运行，两边各贡献30,000条样本'],
        ['A4','掉队剔除与后续推进','5秒延迟触发3秒超时，其余两端继续三轮'],
        ['A5','最终模型推理','固定前20条样本展示，完整测试集准确率97.78%'],
    ],[1.4,5.1,10.2])
    w.h('证据位置',2)
    w.p(f'运行目录：{run.relative_to(ROOT)}。图A1—A5对应终端中显示的本次运行日志摘录；截图像素保持原样。各场景目录内的launch.json、节点.log、metrics.json及final_model.pt分别保存进程命令、原始事件、逐轮指标和模型。')
    w.p('原始证据摘要见运行目录的evidence_manifest.json；图片与源文本映射见docs/terminal_screenshots_manifest.json。复跑方法另见《用户手册》和《终端截图操作》，本附录以下逐图说明实测结果。')

    central=metrics['central']['rounds'];node=central[0]['nodes'][0]
    fault=metrics['straggler']['rounds'];fault_times='、'.join(f'{r["round_s"]:.3f}' for r in fault)
    inference_correct=sum(x['label']==x['prediction'] for x in inference)
    lowest=min(inference,key=lambda x:x['confidence'])
    entries=[
        ('中心训练与通信记录',
         f'进程证据：{pid_line("central")}。每端训练20,000条，三轮参与样本数均为60,000；测试准确率依次为{accuracies("central")}。',
         f'首轮对{node["id"]}的广播Payload为{node["send"]["payload_bytes"]:,} B，完整应用层帧为{node["send"]["wire_bytes"]:,} B；收到该端更新前等待{node["receive"]["wait_s"]:.3f}秒，实际接收与校验耗时{node["receive"]["receive_s"]:.6f}秒。四进程完成模型发送、独立训练、回传和聚合；等待时间含训练与排队，不能视为纯网络传输时延。',
         'central/launch.json、central/server.log、central/metrics.json'),
        ('无中心环形传递',
         f'进程证据：{pid_line("ring")}。画面按轮次列出node1→node2、node2→node3和node3→node1，三圈共九次TCP模型发送；每次Payload为828,540 B、完整帧为828,736 B。',
         f'三圈模型的测试准确率依次为{accuracies("ring")}，最终为{summaries["ring"]["final_accuracy"]:.2%}。节点按顺序接续训练，说明无中心传递链路可运行；该更新顺序与同步FedAvg不同，单次较高准确率不能推出环形拓扑普遍更优。',
         'ring/launch.json、ring/client1.log至client3.log、ring/metrics.json'),
        ('云边端两级聚合',
         f'进程证据：{pid_line("hierarchical")}。两个Edge分别聚合三个Client，每端10,000条；每边每轮贡献30,000条，Cloud每轮合计60,000条。',
         f'三轮均完成两级聚合，最终完整测试集准确率为{summaries["hierarchical"]["final_accuracy"]:.2%}。样本数记录与六端互斥划分一致，Cloud按边缘实际贡献样本量加权；全网通信量须同时计入端到边缘、边缘到云两层。',
         'hierarchical/下的launch.json、edge1.log、edge2.log、server.log和metrics.json'),
        ('掉队剔除与连续推进',
         f'Client3在第1轮注入真实5秒延迟；Server的timeout为3秒，min_clients为2。首轮记录client3超时，三轮均接受client1和client2，每轮参与样本4,000条；聚合阶段耗时依次为{fault_times}秒。',
         '超时后关闭慢节点连接，Client3随后出现Broken pipe，与连接已关闭的记录一致。其余两端持续推进，说明慢节点不会无限阻塞本次训练。最终79.57%来自每端2,000条的小样本容错实验，不作为完整训练数据下的达标判断。',
         'straggler/client3.log、straggler/server.log、straggler/metrics.json'),
        ('最终模型推理',
         f'加载本次中心训练导出的模型，固定展示测试集索引0至19的{len(inference)}条样本，未按预测结果挑选。这些样本中{inference_correct}条预测正确；其中索引{lowest["index"]}预测为{lowest["prediction"]}，置信度为{lowest["confidence"]:.6f}，预测正确并不表示置信度都很高。',
         f'完整10,000条测试集准确率为{summaries["central"]["final_accuracy"]:.2%}；展示样本的正确比例不替代该指标。推理结果与中心最终模型相对应，证明保存模型能够重新加载并输出类别和置信度。',
         'inference.json、central/final_model.pt、central/metrics.json'),
    ]
    for i,(heading,observation,conclusion,source) in enumerate(entries,1):
        entry=reviewed['images'][i-1]
        w.page();w.h(f'A{i} {heading}',2)
        w.fig(Path(entry['file']).name,f'图A{i} {entry["title"]}实测终端截图 运行编号{run.name}',width=15.5 if i==5 else 16.7)
        w.p(observation);w.p(conclusion)
        w.p('日志位置（相对于本附录运行目录）：'+source+'。')


def make_poster(by,agg,upsave,totalsave,timesave):
    font='/System/Library/Fonts/Supplemental/Arial Unicode.ttf'
    pdfmetrics.registerFont(TTFont('PosterCJK',font))
    W,H=2383.94,1683.78;c=canvas.Canvas(str(D/'选题1学术海报A1.pdf'),pagesize=(W,H))
    c.setTitle('TCP联邦学习可靠通信与压缩评估');c.setAuthor('段泽羽 葛思')
    navy=HexColor('#123044');teal=HexColor('#155e75');orange=HexColor('#dd8b25')
    c.setFillColor(HexColor('#f5f8fa'));c.rect(0,0,W,H,fill=1,stroke=0)
    c.setFillColor(navy);c.rect(0,H-240,W,240,fill=1,stroke=0)
    c.setFillColor(white);c.setFont('PosterCJK',56);c.drawString(70,H-88,'TCP联邦学习的可靠通信与压缩评估')
    c.setFont('PosterCJK',28);c.drawString(72,H-140,'计算机网络课程大作业  选题一  |  '+TEAM)
    c.setFont('PosterCJK',24);c.drawString(72,H-193,'23次正式实验 · 3个共同种子 · 3类拓扑 · 34项自动测试 · 全部模型交换经原生TCP')
    margin=60;gap=30;cw=(W-2*margin-2*gap)/3;top=H-275;bottom=160
    for j in range(3):c.setFillColor(white);c.roundRect(margin+j*(cw+gap),bottom,cw,top-bottom,18,fill=1,stroke=0)
    def para(text,x,y,width,size=25,color='#263646',leading=None):
        style=ParagraphStyle('p',fontName='PosterCJK',fontSize=size,leading=leading or size*1.45,textColor=HexColor(color),wordWrap='CJK')
        p=Paragraph(text,style);_,h=p.wrap(width,1400);p.drawOn(c,x,y-h);return y-h-18
    def title(text,j):
        x=margin+j*(cw+gap)+28;y=top-35
        return x,para(text,x,y,cw-56,31,'#155e75')-12
    x,y=title('01 系统与传输协议',0)
    y=para('中心式：1 Server + 3 Client<br/>环形：Client 1 → 2 → 3 → 1<br/>层级：1 Cloud + 2 Edge + 6 Client',x,y,cw-56,28)
    y=para('每端仅加载自己的数据。课程CNN保持不变，共206,922个参数；训练60,000条，独立测试10,000条。',x,y,cw-56)
    y=para('TCP封包',x,y-15,cw-56,29,'#155e75')
    y=para('8B Body长度 → 4B JSON长度<br/>→ JSON Envelope → 参数Payload',x,y,cw-56,27)
    y=para('长度头与正文都循环精确接收；固定16MiB上限；SHA-256校验；检查轮次、客户端和基模型摘要；ACK后提交残差。',x,y,cw-56)
    y=para('容错实测',x,y-15,cw-56,29,'#155e75')
    y=para('Client3真实sleep(5)。3秒deadline关闭掉队连接，另外两端继续下一轮；不足quorum保留原模型，迟到更新不参与。',x,y,cw-56)
    y=para('课堂演示',x,y-15,cw-56,29,'#155e75')
    para('python run.py<br/>python infer.py --model … --data …<br/><br/>逐行JSON记录PID、轮次、模型大小、训练耗时、等待与接收时间。',x,y,cw-56,24)
    x,y=title('02 自定义通信效率问题',1)
    y=para('压缩比更高，是否就更快达到85%准确率？',x,y,cw-56,32,'#123044')
    y=para('四组统一上传模型增量，下载统一FP32。比较FP32、gzip、int8、int8+误差反馈；固定模型、数据和训练预算。',x,y,cw-56)
    y=para('误差反馈闭环',x,y-10,cw-56,29,'#155e75')
    y=para('增量 + 历史残差 → int8量化<br/>→ TCP上传 → 重构与聚合<br/>→ 成功ACK → 提交新残差',x,y,cw-56,26)
    y=para('新残差 = 量化前值 − 重构值。通用量化与EF不是本项目原创；贡献在网络协议集成与实证。',x,y,cw-56,23)
    img_h=(cw-56)*3.6/10
    c.drawImage(str(F/'communication.png'),x,y-img_h,width=cw-56,height=img_h,mask='auto');y-=img_h+20
    y=para(f'上传节省 {upsave*100:.2f}%<br/>双向模型与ACK节省 {totalsave*100:.2f}%',x,y,cw-56,33,'#155e75')
    para('统计包含应用层长度头和元数据，不含TCP/IP头、重传、注册/结束帧与断线残缺帧。',x,y,cw-56,22)
    x,y=title('03 实测结果与结论',2)
    y=para(f'{by["baseline_s42"]["final_accuracy"]*100:.2f}% 基础测试准确率',x,y,cw-56,40,'#155e75')
    y=para('完整10,000样本，3轮本地1epoch；CPU单线程/进程，PyTorch2.8.0。无节流主实验使用42、43、44三个种子。',x,y,cw-56,24)
    for k,label in [('fp32','FP32'),('gzip','gzip'),('int8','int8'),('int8_ef','int8+EF')]:
        y=para(f'{label}：{agg[k]["final_accuracy_mean"]*100:.3f}% ± {agg[k]["final_accuracy_sd"]*100:.3f} pp',x,y,cw-56,24)
    img_h=(cw-56)*3.6/10
    c.drawImage(str(F/'network_time.png'),x,y-img_h,width=cw-56,height=img_h,mask='auto');y-=img_h+20
    y=para(f'1Mbps：int8+EF三轮耗时减少 {timesave*100:.2f}%',x,y,cw-56,30,'#155e75')
    y=para('限速为每连接、每方向的应用层模拟；每个带宽点只有seed42。不是共享Wi-Fi实测。',x,y,cw-56,23)
    para('结论：压缩收益取决于上下行比例、链路与CPU开销。EF在本任务未呈现一致的精度优势，不作普遍优越性声明。',x,y,cw-56,25)
    c.setFillColor(navy);c.roundRect(60,35,W-120,95,14,fill=1,stroke=0)
    para('可复现：源码、原始日志、最终模型、三种子统计、图表脚本、测试与Demo均提供。非PC真实Wi-Fi为可选扩展，尚未实机验证；自定义方案分值待教师审核，扩展总计25分封顶。',85,111,W-170,24,'#ffffff',32)
    c.save()

if __name__=='__main__':main()
