"""Pause a running training job once a complete checkpoint reaches an epoch.

This is used for the group's five-epoch review checkpoints. A partially
completed subsequent epoch is discarded; --resume starts from last.pt.
"""

import argparse
import json
import os
import signal
import time
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--pid", type=int, required=True)
    args = parser.parse_args()
    history = args.output / "history.jsonl"
    checkpoint = args.output / "last.pt"
    while True:
        if not Path(f"/proc/{args.pid}").exists() and os.uname().sysname != "Darwin":
            raise RuntimeError("Training process exited before target epoch")
        if history.exists():
            records = [json.loads(line) for line in history.read_text().splitlines() if line]
            if records and records[-1]["epoch"] >= args.epoch and checkpoint.exists():
                # History is written before the checkpoint; wait for a fully
                # serialized checkpoint before sending an interrupt.
                try:
                    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
                except (EOFError, OSError, RuntimeError):
                    time.sleep(2)
                    continue
                if saved["epoch"] >= args.epoch:
                    os.kill(args.pid, signal.SIGINT)
                    print(json.dumps({"paused_after_epoch": saved["epoch"],
                                      "validation_cer": records[-1]["validation"]["cer"]}), flush=True)
                    return
        time.sleep(5)


if __name__ == "__main__":
    main()
