# 选题 1 · 基于 TCP 的联邦学习系统

[项目说明与测试数据（PDF，4 页）](PROJECT.pdf) · [GitHub 自动测试](https://github.com/getm0ss1moving/network-homework/actions/workflows/check.yml)

**A0 竖版海报**（841 × 1189 毫米） · [打印版 PDF](poster/A0.pdf) · [可编辑版 SVG](poster/A0.svg)

三个独立客户端各自训练一份 MNIST 数据，只交换模型或模型增量。服务器按本轮实际参与的样本数加权平均（FedAvg），每轮在独立的 10,000 张图像上评估。课程的 `model.py` 保持原样。

| 本机复测 · 种子 42 | 运行方式 | 第 3 轮准确率 |
| --- | --- | ---: |
| 中心式 | 1 台服务器 + 3 个客户端，每端 20,000 张 | 97.78% |
| 无中心环形 | 1 → 2 → 3 → 1，传递 3 圈 | 98.23% |
| 云边端 | 1 个云节点 + 2 个边缘节点 + 6 个客户端 | 96.00% |
| 掉队容错 | 第 3 端延迟 5 秒，另两端完成 3 轮，每轮 4,000 张 | 79.57% |

基础要求按全量中心式准确率高于 85% 验收。掉队组只检验超时后能否继续。各节点运行在本机回环地址，通过真实 TCP 连接通信。未进行手机 Wi‑Fi 实测。

本机完整复测共 23 组。与 FP32 相比，8 位量化加误差反馈使三组随机种子的平均上传量减少 **74.84%**，双向总量减少 **37.42%**，平均准确率低 **0.033 个百分点**。时间受机器负载影响，详见项目说明第 3 页。

## 从零开始

使用 Python 3.12，在项目根目录执行以下命令。Windows 的激活命令为 `.venv\Scripts\activate`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch_data.py
python run.py --output runs/demo
python infer.py --model runs/demo/final_model.pt --data data/test_data.pt --count 20
```

数据准备脚本优先使用现有文件和本地 Git 历史，缺件时从仓库固定版本下载。四个文件约 210 MiB，均校验 SHA-256。已有课程数据时可用 `python fetch_data.py --source "/课程原件所在目录" --offline`。仅核验可运行 `python fetch_data.py --check`。

演示默认用 CPU，3 轮，每轮本地训练 1 遍，批量 128，学习率 0.01。控制台实时输出每轮收发字节与耗时。指定的输出目录必须尚不存在，重复运行可省略 `--output` 自动建新目录。

## 演示扩展

```bash
python run.py --topology ring
python run.py --topology hierarchical
python run.py --straggler
python run.py --mode int8 --error-feedback --bandwidth-mbps 1
```

- 环形节点串行更新同一个模型，进程退出后离线评估。云边端把三份训练集各切成互斥的两半，两级都按实际样本数加权。
- 掉队演示默认每端用前 2,000 张，在注册前完成优化器首次加载。服务器超时 3 秒，至少两端才更新。超时节点本次退出，后续轮次由剩余节点推进。若高负载导致正常端也超时，可查看 `server.log` 中的 `client_failed` 和 `round_skipped`。全部轮次都跳过时，程序以失败退出。
- 自定义问题研究低带宽下上传压缩的收益。下发固定使用 32 位浮点数（FP32），上传可选 `fp32`、`gzip` 或 `int8`。误差反馈将上一轮量化遗漏的部分加回下次增量，只在收到接纳确认后保留。限速在每条连接的应用层执行。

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
