"""Check CTC prefix search against exhaustive path enumeration on a tiny example."""

import itertools
import math

import numpy as np

from ctc_beam import prefix_beam_search


def main():
    probabilities = np.array([[0.15, 0.80, 0.05],
                              [0.60, 0.20, 0.20],
                              [0.10, 0.70, 0.20]])
    totals = {}
    for path in itertools.product(range(3), repeat=3):
        old = None
        letters = []
        for token in path:
            if token != old and token:
                letters.append("AB"[token - 1])
            old = token
        text = "".join(letters)
        totals[text] = totals.get(text, 0.0) + math.prod(
            probabilities[t, token] for t, token in enumerate(path))
    expected = max(totals, key=totals.get)
    actual = prefix_beam_search(np.log(probabilities), ["A", "B"],
                                beam_width=20, top_k=2)
    assert expected == actual == "AA"
    print("decoder checks passed")


if __name__ == "__main__":
    main()
