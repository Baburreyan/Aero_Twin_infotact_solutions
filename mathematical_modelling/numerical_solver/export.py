"""Export SI-unit CSVs and reproducibility metadata."""
import csv
import json
from pathlib import Path


def export_1d(path, x, t, history):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['x_m', 'time_s', 'temperature_K'])
        for n, time in enumerate(t):
            w.writerows((xi, time, history[n, i]) for i, xi in enumerate(x))


def export_2d(path, x, y, t, history):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['x_m', 'y_m', 'time_s', 'temperature_K'])
        for n, time in enumerate(t):
            w.writerows((xi, yj, time, history[n, j, i]) for j, yj in enumerate(y) for i, xi in enumerate(x))


def export_metadata(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')
