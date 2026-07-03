#!/usr/bin/env python
"""Inspect PAGA-derived cluster edges with optional TiVelo-style pruning/plotting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc

try:  # optional, but strongly recommended
    import scvelo as scv  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    raise SystemExit("scvelo is required for this script; install via `pip install scvelo`. ")

from scvi.experimental.tivelo.path.process import process_path
from scvi.experimental.tivelo.direction.correct import correct_path


def ensure_neighbors_and_moments(adata, n_neighbors: int = 30) -> None:
    if "neighbors" not in adata.uns:
        use_rep = "X_pca" if "X_pca" in adata.obsm else None
        sc.pp.neighbors(adata, n_neighbors=n_neighbors, use_rep=use_rep)
        scv.pp.moments(adata, n_pcs=min(30, adata.n_vars), n_neighbors=n_neighbors)
    # copy to uns to avoid scvelo bug
    for key in ("distances", "connectivities"):
        if key in adata.obsp:
            adata.uns.setdefault("neighbors", {})[key] = adata.obsp[key]


def ensure_velocity_layer(adata, spliced: str = "Ms", unspliced: str = "Mu") -> None:
    if "velocity" in adata.layers:
        return
    if spliced not in adata.layers or unspliced not in adata.layers:
        raise ValueError("AnnData must contain spliced/unspliced layers (Ms/Mu).")
    scv.pp.filter_and_normalize(adata, min_shared_counts=20)
    scv.pp.moments(adata, n_pcs=30, n_neighbors=30)
    scv.tl.velocity(adata, mode="stochastic", vkey="velocity")


def derive_paga_edges(
    adata,
    group_key: str,
    threshold: float,
    emb_key: str | None = "X_umap",
    njobs: int = 32,
    start_mode: str = "stochastic",
    do_prune: bool = True,
) -> Tuple[List[Dict[str, float]], Dict[str, List[str]] | None]:
    if group_key not in adata.obs:
        raise ValueError(f"Group key '{group_key}' not found in adata.obs")
    if not hasattr(adata.obs[group_key], "cat"):
        adata.obs[group_key] = adata.obs[group_key].astype("category")
    categories = list(adata.obs[group_key].cat.categories)
    if len(categories) < 2:
        raise ValueError(f"Need at least 2 categories in '{group_key}' to compute PAGA")

    scv.tl.paga(adata, groups=group_key)
    paga_mat = adata.uns["paga"].get("transitions_confidence")
    if paga_mat is None:
        return [], None
    matrix = paga_mat.toarray() if hasattr(paga_mat, "toarray") else np.asarray(paga_mat)

    raw_edges: List[Dict[str, float]] = []
    for i, src in enumerate(categories):
        for j, dst in enumerate(categories):
            w = float(matrix[i, j])
            if w >= threshold:
                raw_edges.append({"source": src, "target": dst, "weight": w})

    processed_tree: Dict[str, List[str]] | None = None
    if do_prune:
        path_dict, _ = process_path(adata, group_key, emb_key, njobs=njobs, start_mode=start_mode)
        path_dict, _ = correct_path(path_dict, adata, group_key, tree_gene=None)
        processed_tree = {k: list(v) for k, v in path_dict.items()}

    return raw_edges, processed_tree


def plot_paga(adata, group_key: str, threshold: float, plot_path: Path) -> None:
    scv.pl.paga(
        adata,
        color=group_key,
        layout="fr",
        threshold=threshold,
        show=False,
    )
    plt.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Check PAGA-derived edges with TiVelo pruning")
    parser.add_argument("input", type=Path, help="Path to .h5ad dataset")
    parser.add_argument("group_key", type=str, help="Observation column to group by")
    parser.add_argument("--threshold", type=float, default=0.3, help="Minimum PAGA transition confidence")
    parser.add_argument("--output", type=Path, default=Path("paga_edges.json"), help="Where to write JSON edges")
    parser.add_argument("--plot", type=Path, default=None, help="Optional path to save PAGA plot PNG")
    parser.add_argument("--no-prune", action="store_true", help="Skip TiVelo-style pruning/correction stage")
    args = parser.parse_args()

    adata = sc.read_h5ad(args.input)
    ensure_neighbors_and_moments(adata)
    ensure_velocity_layer(adata)

    raw_edges, tree = derive_paga_edges(
        adata,
        group_key=args.group_key,
        threshold=args.threshold,
        emb_key="X_umap" if "X_umap" in adata.obsm else None,
        do_prune=not args.no_prune,
    )

    payload = {
        "dataset": args.input.name,
        "group_key": args.group_key,
        "threshold": args.threshold,
        "edge_count": len(raw_edges),
        "edges": raw_edges,
    }
    if tree is not None:
        payload["tivelo_tree"] = tree

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    print(f"Saved {len(raw_edges)} edges to {args.output}")

    if args.plot:
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        plot_paga(adata, args.group_key, args.threshold, args.plot)
        print(f"PAGA plot saved to {args.plot}")


if __name__ == "__main__":
    main()
