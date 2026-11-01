"""Export only valid training transcriptions for the portable CRNN language model."""

import argparse
import hashlib
import json
from pathlib import Path

from data import read_manifest, valid_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    rows = valid_rows(read_manifest(args.train_manifest))
    texts = [row["text"] for row in rows]
    payload = {"source": str(args.train_manifest),
               "source_sha256": hashlib.sha256(args.train_manifest.read_bytes()).hexdigest(),
               "training_lines": len(texts), "texts": texts}
    args.output.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "texts"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
