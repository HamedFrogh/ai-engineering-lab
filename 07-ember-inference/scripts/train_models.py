"""Train the draft and target models and save them to artifacts/. Takes about 40 minutes on 4 CPU cores."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ember.model import Config  # noqa: E402
from ember.train import train  # noqa: E402

RUNS = {
    "draft": (Config(vocab=65, ctx=128, dim=64, heads=2, layers=1), 2000, 32, 4e-3),
    "target": (Config(vocab=65, ctx=128, dim=128, heads=4, layers=4), 1800, 16, 2e-3),
}

if __name__ == "__main__":
    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    names = sys.argv[1:] or list(RUNS)
    for name in names:
        cfg, steps, bs, lr = RUNS[name]
        print(f"== {name}: {cfg}", flush=True)
        model, hist = train(cfg, steps, batch_size=bs, lr=lr, log=lambda s: print(s, flush=True))
        model.save(out / f"{name}.npz")
        (out / f"{name}_training.json").write_text(
            json.dumps({"config": cfg.__dict__, "steps": steps, "batch_size": bs, "lr": lr, "history": hist}, indent=1)
        )
