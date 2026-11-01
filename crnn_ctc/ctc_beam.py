"""CTC prefix beam search with an optional train-transcript character trigram prior."""

import math
from collections import Counter
from functools import lru_cache

import numpy as np


NEG_INF = -float("inf")


def logadd(a, b):
    return float(np.logaddexp(a, b))


class CharacterTrigram:
    def __init__(self, texts, vocabulary):
        self.vocab_size = len(vocabulary)
        self.uni, self.bi, self.tri = Counter(), Counter(), Counter()
        self.ctx1, self.ctx2 = Counter(), Counter()
        for text in texts:
            a = b = "<s>"
            for c in text:
                self.uni[c] += 1
                self.bi[b, c] += 1
                self.tri[a, b, c] += 1
                self.ctx1[b] += 1
                self.ctx2[a, b] += 1
                a, b = b, c
        self.total = sum(self.uni.values())
        if not self.total:
            raise ValueError("No training text for language model")

    @lru_cache(maxsize=500_000)
    def log_probability(self, a, b, c):
        p1 = (self.uni[c] + 0.1) / (self.total + 0.1 * self.vocab_size)
        p2 = (self.bi[b, c] + 5.0 * p1) / (self.ctx1[b] + 5.0)
        p3 = (self.tri[a, b, c] + 5.0 * p2) / (self.ctx2[a, b] + 5.0)
        return math.log(0.1 * p1 + 0.3 * p2 + 0.6 * p3)

    def score(self, prefix, char):
        a = prefix[-2] if len(prefix) > 1 else "<s>"
        b = prefix[-1] if prefix else "<s>"
        return self.log_probability(a, b, char)


def prefix_beam_search(log_probs, characters, *, beam_width=8, top_k=6,
                       lm=None, lm_weight=0.0, length_bonus=0.0):
    """Decode one T x (vocab+blank) log-probability array; blank ID is zero."""
    if beam_width < 1 or top_k < 1:
        raise ValueError("beam_width and top_k must be positive")
    beams = {"": (0.0, NEG_INF)}  # prefix -> (ends in blank, ends nonblank)
    for frame in np.asarray(log_probs):
        ids = np.argpartition(frame[1:], -min(top_k, len(characters)))[-min(top_k, len(characters)):] + 1
        ids = sorted(ids, key=lambda idx: -frame[idx])
        next_beams = {}

        def add(prefix, blank=NEG_INF, nonblank=NEG_INF):
            old_blank, old_nonblank = next_beams.get(prefix, (NEG_INF, NEG_INF))
            next_beams[prefix] = (logadd(old_blank, blank), logadd(old_nonblank, nonblank))

        for prefix, (pb, pnb) in beams.items():
            total = logadd(pb, pnb)
            add(prefix, blank=total + float(frame[0]))
            for idx in ids:
                char = characters[int(idx) - 1]
                optical = float(frame[idx])
                if prefix.endswith(char):
                    add(prefix, nonblank=pnb + optical)
                    extension_source = pb
                else:
                    extension_source = total
                if extension_source != NEG_INF:
                    language = lm.score(prefix, char) if lm_weight and lm else 0.0
                    add(prefix + char, nonblank=extension_source + optical +
                        lm_weight * language + length_bonus)
        beams = dict(sorted(next_beams.items(),
                            key=lambda item: logadd(*item[1]), reverse=True)[:beam_width])
    return max(beams, key=lambda prefix: logadd(*beams[prefix]))
