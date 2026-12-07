import csv
import json
from pathlib import Path

import numpy as np

from mathematical_modelling.governing_equations.pinn_engine.collocation import (
    load_config,
    sample_training_and_audit,
)


def main():
    config = load_config()
    training, audit = sample_training_and_audit(config)

    output_dir = Path("outputs") / "collocation"
    output_dir.mkdir(parents=True, exist_ok=True)

    categories = [
        "interior",
        "initial",
        "left",
        "right",
        "top",
        "bottom",
    ]

    arrays = {}
    csv_count = 0

    for category in categories:
        for dataset_name, dataset in (
            ("training", training),
            ("audit", audit),
        ):
            points = dataset[category]

            if points.ndim != 2 or points.shape[1] != 3:
                raise ValueError(
                    f"Unexpected shape for {dataset_name}/{category}: "
                    f"{points.shape}"
                )

            key = f"{dataset_name}_{category}"
            arrays[key] = points

            csv_path = output_dir / f"{dataset_name}_{category}.csv"

            with csv_path.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as file:
                writer = csv.writer(file)
                writer.writerow(["x_m", "y_m", "time_s"])
                writer.writerows(points.tolist())

            csv_count += 1
            print(
                f"Saved {csv_path} | "
                f"{len(points)} points | shape {points.shape}"
            )

    npz_path = output_dir / "collocation_datasets.npz"
    np.savez_compressed(npz_path, **arrays)

    metadata = {
        "project": "AeroTwin",
        "module": "Module 02 - PINN Architecture and Collocation Points",
        "configuration_status": config.get("status", "unspecified"),
        "coordinate_order": ["x", "y", "t"],
        "units": {
            "x": "m",
            "y": "m",
            "t": "s",
            "temperature": "K",
        },
        "training_seed": 42,
        "audit_seed": 2026,
        "training_counts": {
            name: int(len(training[name]))
            for name in categories
        },
        "audit_counts": {
            name: int(len(audit[name]))
            for name in categories
        },
        "training_and_audit_are_separately_sampled": True,
        "note": (
            "Separate random seeds are used for training and audit "
            "sampling. This records separate sampling, not a proof "
            "of statistical independence."
        ),
        "configuration": config,
        "files": {
            "compressed_arrays": npz_path.name,
            "csv_count": csv_count,
        },
    }

    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    print("\nExport completed successfully!")
    print(f"CSV files: {csv_count}")
    print(f"NPZ file: {npz_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Output folder: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
