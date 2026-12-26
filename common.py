"""共享训练、评估和日志。模型来自课程，网络只传参数，不传样本。"""

import hashlib
import json
import random
import time
import threading
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from model import build_model


def setup(seed=42, threads=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


_LOG_LOCK = threading.Lock()


def log(event, **fields):
    with _LOG_LOCK:
        print(
            json.dumps(
                {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **fields},
                ensure_ascii=False,
            ),
            flush=True,
        )


def load_dataset(path, limit=0):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if set(data) != {"images", "labels"}:
        raise ValueError("数据必须仅含 images 和 labels")
    x, y = data["images"], data["labels"]
    if x.ndim != 4 or tuple(x.shape[1:]) != (1, 28, 28) or y.shape != (len(x),):
        raise ValueError("数据 shape 不符合课程约定")
    if x.dtype != torch.float32 or y.dtype != torch.int64:
        raise ValueError("数据 dtype 不符合课程约定")
    if not torch.isfinite(x).all() or y.min() < 0 or y.max() > 9:
        raise ValueError("数据有非法数值")
    if limit:
        x, y = x[:limit], y[:limit]
    return TensorDataset(x, y)


def client_dataset(path, client_id, limit=0):
    if client_id not in {f"client{i}" for i in range(1, 7)}:
        raise ValueError("只能使用 client1 至 client6 的训练数据")
    path = Path(path).resolve()
    if path.name != f"{client_id}_data.pt":
        raise ValueError(f"{client_id} 仅允许加载 {client_id}_data.pt")
    data = load_dataset(path, limit)
    log("data_loaded", client_id=client_id, path=str(path), samples=len(data))
    return data


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def state_hash(state):
    h = hashlib.sha256()
    for key in sorted(state):
        value = state[key].detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def train(state, dataset, *, epochs=1, batch_size=128, lr=0.01, seed=42, device="cpu"):
    torch.manual_seed(seed)
    model = build_model().to(device)
    model.load_state_dict(state)
    model.train()
    # 每轮重置优化器，避免把隐含动量状态带入算法对比。
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, generator=generator
    )
    total_loss = 0.0
    count = 0
    started = time.perf_counter()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(y)
            count += len(y)
    if device == "mps":
        torch.mps.synchronize()
    return cpu_state(model), {
        "train_s": time.perf_counter() - started,
        "train_loss": total_loss / count,
        "examples_seen": count,
    }


def evaluate(state, dataset, batch_size=512):
    model = build_model()
    model.load_state_dict(state)
    model.eval()
    correct = 0
    loss = 0.0
    confusion = torch.zeros(10, 10, dtype=torch.int64)
    with torch.no_grad():
        for x, y in DataLoader(dataset, batch_size=batch_size):
            logits = model(x)
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            loss += torch.nn.functional.cross_entropy(logits, y, reduction="sum").item()
            confusion += torch.bincount(y * 10 + pred, minlength=100).reshape(10, 10)
    return {
        "accuracy": correct / len(dataset),
        "loss": loss / len(dataset),
        "test_samples": len(dataset),
        "confusion_matrix": confusion.tolist(),
    }


def weighted_average(updates):
    """updates 为 [(state, 样本数)]；总是按实际参与客户端的样本数归一化。"""
    if not updates or any(n <= 0 for _, n in updates):
        raise ValueError("聚合需要至少一个正权重更新")
    total = sum(n for _, n in updates)
    first = updates[0][0]
    out = {}
    for key, ref in first.items():
        if not all(key in s and s[key].shape == ref.shape for s, _ in updates):
            raise ValueError("模型键或 shape 不一致")
        out[key] = sum(s[key].double() * (n / total) for s, n in updates).to(ref.dtype)
    return out


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf8")
