# 选题 1 · 基于 TCP 的联邦学习系统

[项目说明、测试报告与用户手册（PDF，7 页）](PROJECT.pdf) · [课程数据集](data/) · [GitHub 自动测试](https://github.com/getm0ss1moving/network-homework/actions/workflows/check.yml)

**A0 竖版海报**（841 × 1189 毫米） · [打印版 PDF](poster/A0-v3.pdf) · [可编辑版 SVG](poster/A0-v3.svg)

三个独立客户端各自训练一份 MNIST 数据，只交换模型或模型增量。服务器按本轮实际参与的样本数加权平均（FedAvg），每轮在独立的 10,000 张图像上评估。课程的 `model.py` 保持原样。

| 本机复测 · 种子 42 | 运行方式 | 第 3 轮准确率 |
| --- | --- | ---: |
| 中心式 | 1 台服务器 + 3 个客户端，每端 20,000 张 | 97.78% |
| 无中心环形 | 1 → 2 → 3 → 1，传递 3 圈 | 98.23% |
| 云边端 | 1 个云节点 + 2 个边缘节点 + 6 个客户端 | 96.00% |
| 掉队容错 | 第 3 端延迟 5 秒，另两端完成 3 轮，每轮 4,000 张 | 79.57% |

基础要求按全量中心式准确率高于 85% 验收。上表使用本机 TCP 回环，掉队组用于检验超时后能否继续。另有真实安卓热点训练，手机三轮均回传并参与聚合，最终准确率为 **97.77%**。

本机完整复测共 23 组。与 FP32 相比，8 位量化加误差反馈使三组随机种子的平均上传量减少 **74.84%**，双向总量减少 **37.42%**，平均准确率低 **0.033 个百分点**。时间受机器负载影响，详见项目说明第 3 页。

## 文档索引

| 课程要求 | 对应内容 | PDF 页码 |
| --- | --- | --- |
| 设计文档 | 三种系统架构图、TCP 封包结构定义、按样本数聚合 | [第 1 页](PROJECT.pdf#page=1) |
| 测试报告 | 最终模型准确率曲线、类别分布、拓扑对照、压缩实验、网络监测日志截图和容错 | [第 2–4 页](PROJECT.pdf#page=2) |
| 用户手册 | 环境配置、数据校验、自动训练和推理、四终端启动顺序、扩展演示与排错 | [第 5–6 页](PROJECT.pdf#page=5) |
| 安卓跨设备实测 | Wi-Fi 拓扑、三轮收发证据、手机计算与接收时间 | [第 7 页](PROJECT.pdf#page=7) |

## 环境配置与数据集

仓库和含数据集的提交包都已包含四份原始课程文件，共约 210 MiB。解压后保留 `data/` 与 `run.py` 的相对位置。依赖装好后，校验数据、训练和推理都可离线完成。

| 文件 | 样本数 | 用途 |
| --- | ---: | --- |
| [client1_data.pt](data/client1_data.pt) | 20,000 | 客户端 1 训练 |
| [client2_data.pt](data/client2_data.pt) | 20,000 | 客户端 2 训练 |
| [client3_data.pt](data/client3_data.pt) | 20,000 | 客户端 3 训练 |
| [test_data.pt](data/test_data.pt) | 10,000 | 服务器评估和离线推理 |

在项目根目录使用 Python 3.12。macOS 或 Linux 执行前两行创建和激活环境。Windows 命令提示符中将前两行换为 `py -3.12 -m venv .venv` 和 `.venv\Scripts\activate.bat`。安装依赖通常需要联网。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch_data.py --check
```

确认出现四行“已校验”。`--check` 只读取本地文件并对照 SHA-256 校验值。缺件时可用 `python fetch_data.py --source "/课程原件所在目录" --offline` 补齐，或用 `python fetch_data.py` 从历史版本恢复。校验失败时先备份并移走损坏的文件，脚本不会覆盖它。

## 启动方式一 · 一键训练与推理

```bash
python run.py --output runs/demo
python infer.py --model runs/demo/final_model.pt --data data/test_data.pt --count 20
python monitor.py runs/demo
```

启动器自动分配本地端口，先启动服务器，再启动 3 个独立客户端。三端注册完成后开始训练。训练结束再运行推理，最后打开 `runs/demo/monitor.html` 查看首轮通信和三轮准确率。使用 `python monitor.py runs/demo --png` 可通过本机 Chrome 或 Chromium 自动截图。

演示默认用 CPU，3 轮，每轮本地训练 1 遍，批量 128，学习率 0.01。控制台实时输出每轮收发字节与耗时。指定的输出目录必须尚不存在，重复运行可省略 `--output` 自动建新目录。

## 启动方式二 · 手动演示多进程

先打开四个终端，都进入项目根目录并激活同一虚拟环境。确认 `runs/manual` 是未使用的新路径。以下每行在一个独立终端运行，手动模式与一键模式任选一种即可。

```bash
python -u server.py --port 9000 --test-data data/test_data.pt --output runs/manual
python -u client.py --port 9000 --client-id client1 --data data/client1_data.pt
python -u client.py --port 9000 --client-id client2 --data data/client2_data.pt
python -u client.py --port 9000 --client-id client3 --data data/client3_data.pt
```

1. 终端 1 运行第一行，看到 `listening` 后保持运行。
2. 在 90 秒内分别启动终端 2、3、4 中的客户端，不要等待上一个客户端结束。若端口被占用，四条命令一起换到同一空闲端口。
3. 服务器收到三次 `registered` 后并行训练。观察下发 `broadcast`、回传 `update_received`、聚合 `aggregated` 和评估 `evaluation`。三轮结束、进程退出后执行以下推理命令。

```bash
python infer.py --model runs/manual/final_model.pt --data data/test_data.pt --count 20
```

手动模式的通信事件直接输出在各自终端。需要自动保存原始日志并生成监测图时使用一键模式。

## 演示扩展

```bash
python run.py --topology ring
python run.py --topology hierarchical
python run.py --straggler
python run.py --mode int8 --error-feedback --bandwidth-mbps 1
```

- 环形依次启动节点 1、2、3，每个节点先监听再连接后继。模型按 1 → 2 → 3 → 1 串行更新，进程退出后离线评估。
- 云边端先把三份训练集各切成互斥的两半，再启动云端、两个边缘和六个客户端。客户端 1–3 归边缘 1，4–6 归边缘 2。边缘等本组三端注册完成后向云端注册，两级都按实际样本数加权。
- 掉队演示默认每端用前 2,000 张，在注册前完成优化器首次加载。服务器超时 3 秒，至少两端才更新。超时节点本次退出，后续轮次由剩余节点推进。若高负载导致正常端也超时，可查看 `server.log` 中的 `client_failed` 和 `round_skipped`。全部轮次都跳过时，程序以失败退出。
- 自定义问题研究低带宽下上传压缩的收益。下发固定使用 32 位浮点数（FP32），上传可选 `fp32`、`gzip` 或 `int8`。误差反馈将上一轮量化遗漏的部分加回下次增量，只在收到接纳确认后保留。限速在每条连接的应用层执行。

## 安卓热点训练与网页展示

Mac 通过 Wi-Fi 连接安卓热点。Mac 运行服务器与客户端 1、2，手机在 Termux 里运行客户端 3。三端各有 20,000 张训练图，三轮准确率为 **94.27% → 96.85% → 97.77%**。归档实测的三轮训练与评估共 **54.85 秒**，双向模型与确认帧约 **14.924 MB**。报告中的本机限速实验和本节安卓实验采用各自的运行记录。

下载 [离线展示网页](results/android-wifi/showcase.html) 到本地后双击打开，可切换推理样本、误判样本和三轮 TCP 日志。实验编号、逐轮指标和网页内保存的收发事件见 [安卓实测数据](results/android-wifi/README.md)。

1. 安卓安装 [Termux](https://github.com/termux/termux-app#installation)，执行 `pkg update && pkg upgrade`，再执行 `pkg install python-torch python-numpy`。复制本项目的 `client.py`、`codec.py`、`common.py`、`federation.py`、`model.py`、`transport.py` 和 `data/client3_data.pt` 到 Termux，保持相对目录。也可以下载本仓库 ZIP 后解压。
2. 安卓开热点，Mac 加入并查出自己的 Wi-Fi IPv4 地址。在已激活虚拟环境的 Mac 终端执行下方命令，将示例地址替换为当前 Mac 的热点 IP。

```bash
python wifi_demo/launch.py 10.54.194.76 --full
```

3. 等 Mac 打印监听后，在 90 秒内把 Mac 终端给出的命令粘贴到手机的项目目录。全量模式使用 `--limit 0`，手机应以 20,000 张注册。
4. 每轮三端均回传且共 60,000 张才通过全量验收。验收后脚本把原始日志和 `展示.html` 保存到新建的 `runs/wifi_full_...`，更新 `runs/wifi_latest.html`，并用 Mac 默认浏览器打开本次页面。加 `--no-open` 时只生成页面。

略去 `--full` 可先做每端 2,000 张的一轮联调。实验使用可信局域网，监听地址只绑定到所填的 Mac IP。

## 复测与证据

```bash
python -m unittest discover -s tests -v
python retest.py --suite core
python retest.py --suite full --output runs/full
python verify_runs.py runs/full
python monitor.py runs/full/fp32_42 --png
```

`core` 跑 7 组，`full` 跑 23 组，任选其一。二者都先跑单元测试，保存原始数据分布和实验参数，最后重新加载各组模型复评。最后两条命令分别用于独立复核和生成监测图，路径按实际输出目录替换。截图依赖本机 Chrome 或 Chromium，省略 `--png` 只生成 HTML。

| 文件 | 读什么 |
| --- | --- |
| `runbook.json`、`tests.log`、`results.csv` | 环境、类别统计、用例、测试记录和按组汇总的结果 |
| `组名/launch.json`、`组名/*.log` | 进程号、端口、命令与各节点逐条事件 |
| `组名/metrics.json`、`组名/summary.json` | 逐轮准确率、混淆矩阵、参与节点、时间与通信量 |
| `组名/final_model.pt`、`inference.json` | 最终权重、中心基线固定前 20 条推理 |

`results.csv` 对分层组统计两层流量，环形按单向发送计一次。流量包括应用层模型帧和聚合确认，排除注册、关闭与 TCP/IP 包头。计时和精度的比较条件见项目说明。

## 代码入口

`run.py` 管理进程，`server.py`、`edge.py`、`client.py` 和 `ring.py` 实现各角色。`transport.py` 负责按长度读写 TCP 帧，`codec.py` 编解码张量，`federation.py` 管理并发、轮次和超时，`common.py` 包含训练、评估与加权聚合。仅在可信实验网络内使用，摘要校验不提供身份认证或加密。
