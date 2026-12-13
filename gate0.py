"""Reproduce the frozen RWKV screen. No training, network or downloads."""
import argparse
import hashlib
import json
import runpy
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "Рекурентные Нейронные сети"
CODE = BASE / "RNN - КОД"
GATE = BASE / "RNN - ГОЛОС" / "ГЕЙТ-0"
sys.path.insert(0, str(CODE / "E0 - сколько проживёт петля на своём ж выходе"))
from e0 import config, metrics, model


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--checkpoint", type=Path, default=CODE / "МОДЕЛИ" /
                        "rwkv7-g1d-0.1b-20260129-ctx8192.pth")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / time.strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--controls", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Choose a CUDA-enabled Python or pass --device cpu.")
    if args.batch < 1:
        parser.error("batch must be positive")
    if not args.checkpoint.is_file():
        parser.error("Provide the original RWKV checkpoint with --checkpoint")
    files = [GATE / f"rows-{tag}.npy" for tag in "ABC"] + args.controls
    if len({p.stem.casefold() for p in files}) != len(files):
        parser.error("control files must have unique names")
    measure = runpy.run_path(str(GATE / "измерить-различимость.py"))
    torch.manual_seed(1)
    cfg = config.Config(device=args.device, kernel="torch", ce_batch=args.batch)
    net, info = model.prepare(cfg, str(args.checkpoint))
    result = dict(checkpoint_sha256=digest(args.checkpoint), e0=config.VERSION,
                  torch=str(torch.__version__), numpy=np.__version__, batch=args.batch,
                  hardware=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
                  model=info, datasets={})
    args.output.mkdir(parents=True, exist_ok=False)
    print(args.output, flush=True)
    for path in files:
        rows = np.load(path, allow_pickle=False)
        if rows.shape != (256, 512) or rows.dtype != np.uint16:
            raise ValueError(f"{path.name}: expected uint16[256,512]")
        start = time.perf_counter()
        err = metrics.cross_entropy_bits_per_row(net, rows, args.device, batch=args.batch)
        if not np.all(np.isfinite(err)) or np.any(err <= 0):
            raise ValueError("Invalid CE")
        np.save(args.output / (path.stem + "-err.npy"), err)
        result["datasets"][path.stem] = dict(sha256=digest(path),
            ratios=measure["ratios"](err), bootstrap=measure["bootstrap"](err),
            seconds=round(time.perf_counter()-start, 2))
        measure["report"](path.name, err)
        print(flush=True)
    (args.output / "gate0.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
