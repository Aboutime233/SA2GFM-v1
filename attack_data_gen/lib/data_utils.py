"""Load graph tensors used by the attack pipeline."""

from __future__ import annotations

import torch

from lib.paths import paths


def load_graph(dataset_name: str) -> torch.Tensor:
    """
    Load `Data` from `{SA2GFM_DATA_ROOT}/ori/{dataset_name}.pt`.
    Downstream attacks expect at least: `enhanced_x_64`, `edge_index`, `y`.
    """
    p = paths.graph_ori_dir / f"{dataset_name}.pt"
    if not p.is_file():
        raise FileNotFoundError(
            f"Missing graph file: {p}\n"
            f"Set SA2GFM_DATA_ROOT to the directory that contains `ori/` "
            f"(current data_root={paths.data_root})."
        )
    # PyTorch 2.6+ defaults weights_only=True; PyG Data objects need weights_only=False.
    try:
        return torch.load(p, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(p, map_location="cpu")
