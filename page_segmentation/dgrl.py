"""Strict reader for CASIA's public 8-bit DGRL text-line files.

Format: https://nlpr.ia.ac.cn/databases/handwriting/Offline_database.html
Labels are evaluation metadata, never inputs to segmentation.
"""
from dataclasses import dataclass
from pathlib import Path
import struct


@dataclass
class TextLine:
    index: int
    top: int
    left: int
    height: int
    width: int
    tokens: list[str]
    raw_codes: list[str]
    invalid_indices: list[int]
    pixels: bytes

    @property
    def text(self):
        return ''.join(self.tokens)

    def image(self):
        from PIL import Image
        return Image.frombytes('L', (self.width, self.height), self.pixels)


def read_page(path):
    path = Path(path)
    data = path.read_bytes()
    offset = 0

    def take(n):
        nonlocal offset
        if n < 0 or offset + n > len(data):
            raise ValueError(f'{path.name}: truncated at byte {offset}, need {n}')
        value = data[offset:offset+n]
        offset += n
        return value

    def uint():
        return struct.unpack('<I', take(4))[0]

    size = uint()
    if not 36 <= size <= len(data):
        raise ValueError(f'{path.name}: invalid header size {size}')
    header = take(size-4)
    if not header[:8].rstrip(b'\0').startswith(b'DGR'):
        raise ValueError(f'{path.name}: unrecognized format')
    encoding = header[-24:-4].rstrip(b'\0').decode('ascii')
    code_length, bits = struct.unpack('<HH', header[-4:])
    if encoding not in ('GB', 'GBK', 'ASCII') or code_length not in (1, 2, 4) or bits != 8:
        raise ValueError(f'{path.name}: unsupported {encoding}/{code_length}/{bits}')
    page_height, page_width, count = uint(), uint(), uint()
    if not 0 < page_height <= 100000 or not 0 < page_width <= 100000 or count > 10000:
        raise ValueError(f'{path.name}: invalid page dimensions or line count')
    lines = []
    for index in range(count):
        n = uint()
        if n > 100000:
            raise ValueError(f'{path.name}: unreasonable character count')
        codes = [take(code_length) for _ in range(n)]
        tokens, invalid = [], []
        for i, code in enumerate(codes):
            try:
                if all(b == 255 for b in code):
                    raise ValueError('garbage label')
                token = code.rstrip(b'\0').decode('ascii' if encoding == 'ASCII' else 'gbk')
                if len(token) != 1:
                    raise ValueError('not a single character')
            except (UnicodeError, ValueError):
                token = '\ufffd'
                invalid.append(i)
            tokens.append(token)
        top, left, height, width = uint(), uint(), uint(), uint()
        if not 0 < height <= page_height or not 0 < width <= page_width:
            raise ValueError(f'{path.name}: invalid line dimensions at line {index}')
        pixels = take(height*width)
        lines.append(TextLine(index, top, left, height, width, tokens,
                              [c.hex() for c in codes], invalid, pixels))
    if offset != len(data):
        raise ValueError(f'{path.name}: {len(data)-offset} unparsed trailing bytes')
    return {'height': page_height, 'width': page_width, 'encoding': encoding,
            'code_length': code_length, 'bits': bits, 'lines': lines}
