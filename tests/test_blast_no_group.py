"""Regression tests for Neighbor BLAST and kNN annotation without a group obs column."""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from fastapi.testclient import TestClient

import orrery
from orrery import analysis
from orrery.bundle import Bundle
from orrery.server import create_app


def _make_no_group_h5ad(path: Path, n_cells: int = 80) -> Path:
    rng = np.random.default_rng(11)
    types = np.repeat(np.arange(4), n_cells // 4)
    centers = rng.normal(0.0, 3.0, size=(4, 12)).astype(np.float32)
    X_pca = centers[types] + rng.normal(0.0, 0.3, size=(n_cells, 12)).astype(np.float32)
    X_umap = rng.normal(size=(n_cells, 2)).astype(np.float32)
    obs = pd.DataFrame(
        {"cell_type": pd.Categorical([f"Type_{t}" for t in types])},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    adata = ad.AnnData(
        X=sp.csr_matrix((n_cells, 4), dtype=np.float32),
        obs=obs,
        obsm={"X_umap": X_umap, "X_pca": X_pca},
    )
    adata.write_h5ad(path)
    return path


def test_blast_and_annotate_without_group_column(tmp_path: Path):
    h5 = _make_no_group_h5ad(tmp_path / "no_group.h5ad")
    bundle_dir = orrery.build(h5, tmp_path / "no_group.orrery", name="PBMC Only", gene_index=False)
    bundle = Bundle(bundle_dir)
    try:
        atlas = bundle.primary_atlas()
        assert analysis.pick_group_column(atlas) is None

        bl = analysis.blast(bundle, atlas, atlas, np.array([0], dtype="<u4"), k=8)
        assert bl["group_field"] is None
        assert len(bl["hits"]) == 8
        assert all(h["group"] == "PBMC Only" for h in bl["hits"])
        assert all(h["same_group"] is True for h in bl["hits"])

        ann = analysis.annotate(bundle, atlas, atlas, np.arange(5, dtype="<u4"), k=10)
        assert ann["prediction"]["primary_label"] == "Type_0"
        assert len(ann["hits"]) == 10
        assert all(h["group"] == "PBMC Only" for h in ann["hits"])
    finally:
        bundle.close()


def test_http_blast_and_annotation_without_group_column(tmp_path: Path):
    h5 = _make_no_group_h5ad(tmp_path / "no_group_http.h5ad")
    bundle_dir = orrery.build(h5, tmp_path / "no_group_http.orrery", name="HTTP Atlas", gene_index=False)
    app = create_app([bundle_dir])
    with TestClient(app) as client:
        cat = client.post("/call/catalog", json={}).json()
        aid = cat["maps"][0]["id"]
        rev = cat["maps"][0]["rev"]

        r_bl = client.post("/call/blast", json={"atlas": aid, "rev": rev, "row": 0, "k": 6})
        assert r_bl.status_code == 200
        bl = r_bl.json()
        assert bl["group_field"] is None
        assert len(bl["hits"]) == 6
        assert all(h["group"] == "HTTP Atlas" and h["same_group"] is True for h in bl["hits"])

        r_ann = client.post("/call/annotation", json={"atlas": aid, "rev": rev, "row": 0})
        assert r_ann.status_code == 200
        ann = r_ann.json()
        assert ann["prediction"]["primary_label"] == "Type_0"
        assert len(ann["hits"]) > 0
        assert all(h["group"] == "HTTP Atlas" and h["same_group"] is True for h in ann["hits"])
