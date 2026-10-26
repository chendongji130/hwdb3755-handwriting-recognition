# Frozen line recognizer

Status: FALL_BACK_TO_FROZEN_04I_B

Run: `python pipeline.py line.png --device cpu`

The input must be a known text-line region. This package does not locate text lines on whole pages.
See inference_config.json and the parent summary.json for the selected method and development metrics.
No official-test result is claimed for this checkpoint. The previously inspected development set is not a new blind test.
Character alignment and synthetic validity labels are proxies, not measured segmentation accuracy.
