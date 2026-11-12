"""Convert recognized ASCII commas to Chinese commas in a separate text file.

Use only for Chinese prose: this also converts commas in numbers or English.
The source and existing output files are never overwritten.
"""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Original UTF-8 recognition output")
    parser.add_argument("output", type=Path, help="New UTF-8 display output")
    args = parser.parse_args()
    text = args.input.read_text(encoding="utf-8-sig")
    with args.output.open("x", encoding="utf-8", newline="") as out:
        out.write(text.replace(",", "，"))
    print(f"Converted {text.count(',')} comma(s); original preserved: {args.input}")


if __name__ == "__main__":
    main()
