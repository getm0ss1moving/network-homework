# 选题一 基于TCP通信的联邦学习系统

段泽羽 524030910150 · 葛思 524030910149

## 从这里开始

- [项目报告](docs/选题1项目报告.docx)：系统设计、协议、实验图表、结果与限制。
- [学生自定义问题Proposal](docs/学生自定义问题Proposal.docx)：可申请25分评估的通信效率问题及实测证据，分值待教师审核。
- [A1学术海报](docs/选题1学术海报A1.pdf)：单页横版，可直接打印或投屏。
- [用户手册](docs/用户手册.md)：依赖、四终端启动、全部拓扑、限速、故障与推理命令。
- [五分钟现场演示](docs/现场演示脚本.md)：展示顺序、答辩问题和终端截图步骤。
- [独立验收记录](docs/独立验收记录.md)：修复过程及独立复核证据。
- [两人分工建议](docs/两人分工建议.docx)：技术主责、交叉复核、均衡答辩与实际执行记录表。
- [终端截图操作](docs/终端截图操作.md)：双击根目录“终端截图演示.command”，逐屏运行并暂停截图。
- [终端截图核对记录](docs/终端截图核对记录.md)：五张用户实拍图、运行目录、关键字段和原始文件映射。

## 本机运行

```sh
./run.sh --rounds 3 --output results/my_demo
```

输出目录不可与已有实验重复。本机脚本通过`.python-path`复用已有PyTorch环境；移机后请建立自己的虚拟环境：

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --output results/my_demo
python infer.py --model results/my_demo/final_model.pt --data ../test_data.pt --count 20
```

四份课程`.pt`数据放在工程上一级目录；完整提交压缩包已包含。工程不需下载训练数据，客户端不会加载其他客户端数据。

## 实现范围

基础四进程、8字节长度前缀、精确收发、多线程、样本加权、逐行JSON日志；环形三节点；1云2边6端；真实sleep(5)掉队及deadline；FP32/gzip/int8/int8加误差反馈；异常包与残差提交保护。

正式实验共23次：三种子×四编码12次、两带宽×四编码8次、环形/层级/掉队3次。基础seed42完整测试集准确率97.78%。34项自动测试已通过。原始日志、PID/端口、配置、模型和图表数据均在results中。

**评分事实**：基础75%，扩展总计25分封顶，自定义分值须教师/助教审核。非PC真实Wi-Fi是可选10分扩展，尚未实机验证；安卓手机并非完成基础作业的必需条件。

五张正式终端内容截图已补齐并插入报告，对应用户实际运行目录`results/terminal_capture/20261115_203005`，PID、轮次、样本量、字节、耗时和精度已与原始日志核对。图片保持用户提供的原始PNG字节，归档映射与摘要见`docs/terminal_screenshots_manifest.json`。此前批处理验证保留在`results/terminal_capture/validation_20261115`；两次演示均不进入原23次正式对照统计。原日志排版图继续明确标为“非终端截图”。分工以建议形式写入报告，实际完成内容和贡献比例由两位据实记录。

## 文件组织

- `server.py` / `client.py`：中心式及云端、端侧入口。
- `edge.py` / `ring.py`：边缘聚合与无中心环。
- `transport.py`：纯socket分帧与模拟链路；`codec.py`：有界张量编码与EF。
- `federation.py`：并发聚合、quorum、过期更新与超时清理。
- `common.py` / 原版`model.py`：训练评估与数据路径控制。
- `run.py` / `experiment_suite.py`：独立进程启动器与预定实验矩阵。
- `prepare_data.py`：离线六端互斥划分；`infer.py`：独立推理。
- `analyze_results.py` / `plot_results.py` / `build_documents.py`：汇总、图表与文档再生成。
- `verify_submission.py`：输入哈希、23次正式实验、JSON日志与checkpoint核对。
- `terminal_demo.py` / `终端截图演示.command`：五屏真实运行、逐屏暂停和证据清单。
- `team_plan.py`：报告与独立分工建议的共同内容来源。
- `screenshot_evidence.py`：将已审阅截图绑定到本次运行并检查图片、文本与运行清单哈希。
- `tests/`：34项协议、codec与业务测试。

`results/archive_pre_qa`保留修复前真实记录，不进入最终统计。双向通信指标指训练阶段完整应用层模型帧与ACK，不包括TCP/IP头、重传、注册/结束消息或断线残缺帧。层级全网流量使用analysis.csv中的all_layers_bytes。

## 复现全部检查

```sh
python -m unittest discover -s tests -v
python experiment_suite.py --group compression
python experiment_suite.py --group topologies
python experiment_suite.py --group network
python analyze_results.py
python verify_submission.py
```

已有完整实验会被保留，重新测量请换输出目录或先将旧结果移入单独归档。报告生成依赖在requirements-report.txt；字体与文档渲染需按具体操作系统调整，运行系统本身只需要torch和numpy。
