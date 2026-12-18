import json
import time

import yaml


class Experiment:
    def __init__(self, root, opt):
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        self.writer = None
        self.started = time.monotonic()
        self.name = opt["name"]
        if opt["logger"].get("use_tb_logger"):
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(root / "tensorboard"))
        (root / "options.yml").write_text(yaml.safe_dump(opt, sort_keys=False), encoding="utf8")

    def write(self, step, metrics):
        elapsed = round(time.monotonic() - self.started, 2)
        record = {"iter": step, "elapsed": elapsed, **metrics}
        with (self.root / "metrics.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(record) + "\n")
        message = " ".join(f"{k}={v:.6g}" for k, v in metrics.items())
        print(f"[{self.name}] iter={step} {message}", flush=True)
        if self.writer:
            for key, value in metrics.items():
                self.writer.add_scalar(key, value, step)

    def close(self):
        if self.writer:
            self.writer.close()
