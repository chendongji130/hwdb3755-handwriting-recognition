"""Export a development line by manifest ID, without using labels to crop characters."""
from pathlib import Path
import argparse
import json
from dgrl import read_page

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('line_id')
    parser.add_argument('--split', choices=['train', 'val'], default='val')
    args = parser.parse_args()
    manifest = ROOT/'manifests'/f'{args.split}.jsonl'
    with manifest.open(encoding='utf-8') as stream:
        row = next((r for raw in stream if (r := json.loads(raw))['id'] == args.line_id), None)
    if row is None:
        parser.error(f'Unknown {args.split} line ID: {args.line_id}')
    line = read_page(ROOT.parent/row['source'])['lines'][row['line_index']]
    out = ROOT/'examples'/args.split
    out.mkdir(parents=True, exist_ok=True)
    line.image().save(out/f'{args.line_id}.png')
    print(out/f'{args.line_id}.png')


if __name__ == '__main__':
    main()
