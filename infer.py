"""用实验导出的最终模型做离线推理；测试集从未参与本地训练。"""

import argparse
import torch
from model import build_model
from common import load_dataset, setup, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--output")
    a = p.parse_args()
    setup()
    dataset = load_dataset(a.data)
    model = build_model()
    model.load_state_dict(torch.load(a.model, map_location="cpu", weights_only=True))
    model.eval()
    x, y = dataset.tensors
    with torch.no_grad():
        probs = model(x[: a.count]).softmax(1)
    rows = [
        {
            "index": i,
            "label": int(y[i]),
            "prediction": int(probs[i].argmax()),
            "confidence": float(probs[i].max()),
        }
        for i in range(min(a.count, len(x)))
    ]
    for row in rows:
        print(row)
    if a.output:
        write_json(a.output, rows)


if __name__ == "__main__":
    main()
