from __future__ import annotations

import os
import shlex
import subprocess
import sys
import textwrap
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import streamlit as st


@dataclass
class WandbConfig:
    enabled: bool
    entity: str
    project: str
    group: str
    run_name: str
    run_id: str

    def run_path(self) -> str:
        return f"{self.entity}/{self.project}/{self.run_id}"

    def run_url(self) -> str:
        # Works for the common W&B URL layout.
        return f"https://wandb.ai/{self.entity}/{self.project}/runs/{self.run_id}"


def _q(value: str) -> str:
    return shlex.quote(str(value))


def _maybe_import_datasets() -> Tuple[List[str], Optional[str]]:
    try:
        from scvi.experimental.velovi_improvements.datasets import VELOVI_DATASETS

        names = sorted(VELOVI_DATASETS.keys())
        return names, None
    except Exception as exc:  # pragma: no cover
        return [], f"Could not import dataset registry: {exc}"


def _build_runner_args(
    *,
    data_dir: str,
    datasets: List[str],
    output_dir: str,
    config: Dict[str, object],
) -> List[str]:
    args: List[str] = [
        sys.executable,
        "-m",
        "scvi.experimental.velovi_improvements.runner",
        data_dir,
        "--datasets",
        ",".join(datasets),
        "--output-dir",
        output_dir,
    ]

    def add_flag(flag: str, enabled: bool):
        if enabled:
            args.append(flag)

    def add_kv(flag: str, value: object):
        if value is None:
            return
        args.extend([flag, str(value)])

    add_kv("--warmup-epochs", config.get("warmup_epochs"))
    add_kv("--total-epochs", config.get("total_epochs"))
    add_kv("--batch-size", config.get("batch_size"))
    add_kv("--latent-dim", config.get("latent_dim"))
    add_kv("--hidden-dim", config.get("hidden_dim"))
    add_kv("--num-workers", config.get("num_workers"))
    add_flag("--skip-preprocess", bool(config.get("skip_preprocess")))
    add_flag("--plot-results", bool(config.get("plot_results")))
    add_flag("--disable-scvelo-dynamic", not bool(config.get("enable_scvelo_dynamic")))
    add_kv("--scvelo-n-jobs", config.get("scvelo_n_jobs"))

    # GNN
    add_flag("--disable-gnn", not bool(config.get("enable_gnn")))
    add_flag("--enable-gnn-latent", bool(config.get("enable_gnn_latent")))
    add_kv("--gnn-epochs", config.get("gnn_epochs"))
    add_kv("--gnn-batch-size", config.get("gnn_batch_size"))
    add_kv("--gnn-hidden-dim", config.get("gnn_hidden_dim"))
    add_kv("--gnn-dropout", config.get("gnn_dropout"))
    add_kv("--gnn-neighbor-source", config.get("gnn_neighbor_source"))
    add_flag("--gnn-attention", bool(config.get("gnn_attention")))
    add_flag("--gnn-gate", bool(config.get("gnn_gate")))

    add_kv("--velocity-laplacian-weight", config.get("velocity_laplacian_weight"))
    add_kv("--velocity-angle-weight", config.get("velocity_angle_weight"))
    add_kv("--gnn-continuity-weight", config.get("gnn_continuity_weight"))
    add_kv("--gnn-continuity-horizon", config.get("gnn_continuity_horizon"))

    # Transformer
    add_flag("--enable-transformer-refinement", bool(config.get("enable_transformer")))
    add_kv("--stream-embed", config.get("stream_embed"))
    add_kv("--transformer-epochs", config.get("transformer_epochs"))
    add_kv("--transformer-hidden-dim", config.get("transformer_hidden_dim"))
    add_kv("--transformer-layers", config.get("transformer_layers"))
    add_kv("--transformer-heads", config.get("transformer_heads"))
    add_kv("--transformer-dropout", config.get("transformer_dropout"))
    add_kv("--transformer-batch-size", config.get("transformer_batch_size"))
    add_kv("--transformer-learning-rate", config.get("transformer_lr"))
    add_kv("--transformer-weight-smooth", config.get("transformer_weight_smooth"))
    add_kv("--transformer-weight-direction", config.get("transformer_weight_direction"))
    add_kv("--transformer-weight-alignment", config.get("transformer_weight_alignment"))
    add_kv("--transformer-weight-supervised", config.get("transformer_weight_supervised"))
    add_kv("--transformer-max-neighbors", config.get("transformer_max_neighbors"))
    add_kv("--transformer-neighbor-max-distance", config.get("transformer_neighbor_max_distance"))
    add_kv("--transformer-weight-celltype", config.get("transformer_weight_celltype"))
    add_kv("--transformer-weight-celltype-dir", config.get("transformer_weight_celltype_dir"))
    add_kv("--transformer-weight-celltype-mag", config.get("transformer_weight_celltype_mag"))
    add_kv("--transformer-aux-cluster-loss-weight", config.get("transformer_aux_cluster_loss_weight"))

    # PAGA edges for refinement
    add_flag("--use-paga-for-refinements", bool(config.get("use_paga_for_refinements")))

    # TIvelo guidance
    add_flag("--transformer-use-tivelo", bool(config.get("transformer_use_tivelo")))
    add_kv("--transformer-tivelo-threshold", config.get("transformer_tivelo_threshold"))
    add_kv("--transformer-tivelo-threshold-trans", config.get("transformer_tivelo_threshold_trans"))
    add_kv("--tivelo-prior-strength", config.get("tivelo_prior_strength"))
    add_kv("--tivelo-tree-gene", config.get("tivelo_tree_gene"))
    add_kv("--tivelo-epochs", config.get("tivelo_epochs"))
    add_kv("--tivelo-batch-size", config.get("tivelo_batch_size"))
    add_kv("--tivelo-loss-fun", config.get("tivelo_loss_fun"))
    add_kv("--tivelo-alpha1", config.get("tivelo_alpha1"))
    add_kv("--tivelo-alpha2", config.get("tivelo_alpha2"))
    add_flag("--tivelo-only-spliced", bool(config.get("tivelo_only_spliced")))
    add_flag("--tivelo-no-constrain", not bool(config.get("tivelo_constrain")))
    add_flag("--tivelo-no-filter-genes", not bool(config.get("tivelo_filter_genes")))

    # Checkpoints
    add_flag("--disable-checkpoints", not bool(config.get("use_checkpoints")))
    add_flag("--pretrained", bool(config.get("pretrained")))
    add_kv("--checkpoint-dir", config.get("checkpoint_dir"))

    # W&B
    add_flag("--use-wandb", bool(config.get("wandb_enabled")))
    add_kv("--wandb-entity", config.get("wandb_entity"))
    add_kv("--wandb-project", config.get("wandb_project"))
    add_kv("--wandb-run-group", config.get("wandb_group"))

    return args


def _build_runai_submit_cmd(
    *,
    job_name: str,
    cpus: int,
    memory: str,
    gpus: int,
    conda_env: str,
    working_dir: str,
    env: Dict[str, str],
    runner_args: List[str],
) -> str:
    env_prefix = " ".join(f"{k}={_q(v)}" for k, v in env.items() if v is not None)
    python_cmd = " ".join(_q(x) for x in runner_args)
    inner = f"{env_prefix} {python_cmd}".strip()

    cmd = textwrap.dedent(
        f"""
        runai-bgu submit cmd \
          -n {_q(job_name)} \
          -c {int(cpus)} \
          -m {_q(memory)} \
          -g {int(gpus)} \
          --conda {_q(conda_env)} \
          --working-dir {_q(working_dir)} \
          -- {_q(inner)}
        """
    ).strip()
    return cmd


st.set_page_config(page_title="veloVI improvements", layout="wide")
st.title("veloVI improvements — Run Builder")

tab_run, tab_replot = st.tabs(["Submit run", "Re-plot from W&B"])

with tab_run:
    dataset_names, dataset_err = _maybe_import_datasets()
    if dataset_err:
        st.warning(dataset_err)

    colA, colB = st.columns([1, 1])
    with colA:
        backend = st.selectbox("Backend", ["RunAI (submit job)", "Local (run here)"])
        data_dir = st.text_input("DATA_DIR", value="$HOME/scvi-tools/data")
        output_dir = st.text_input("OUTPUT_DIR", value="results/ui_runs")
        datasets = st.multiselect("Datasets", options=dataset_names, default=["pancreas_endocrinogenesis"] if "pancreas_endocrinogenesis" in dataset_names else [])
        if not datasets:
            datasets = [st.text_input("Dataset (manual)", value="pancreas_endocrinogenesis")]

    with colB:
        st.subheader("Compute")
        cpus = st.number_input("CPUs", min_value=1, max_value=512, value=128, step=1)
        memory = st.text_input("Memory", value="256G")
        gpus = st.number_input("GPUs", min_value=0, max_value=8, value=2, step=1)
        conda_env = st.text_input("Conda env path", value="velovi-gnn")
        working_dir = st.text_input("Working dir", value="$HOME/scvi-tools")
        job_name = st.text_input("Job name", value=f"velovi-ui-{uuid.uuid4().hex[:6]}")

    st.divider()
    st.subheader("Training / variants")
    col1, col2, col3 = st.columns(3)
    with col1:
        warmup_epochs = st.number_input("warmup_epochs", 0, 2000, 120, 10)
        total_epochs = st.number_input("total_epochs", 1, 5000, 400, 10)
        batch_size = st.number_input("batch_size", 1, 8192, 256, 32)
        latent_dim = st.number_input("latent_dim", 2, 128, 10, 1)
        hidden_dim = st.number_input("hidden_dim", 16, 2048, 256, 16)
        num_workers = st.number_input("num_workers", 0, 32, 0, 1)

    with col2:
        skip_preprocess = st.checkbox("skip_preprocess", value=True)
        enable_scvelo_dynamic = st.checkbox("enable_scvelo_dynamic", value=True)
        scvelo_n_jobs = st.number_input("scvelo_n_jobs", 1, 128, 32, 1)
        plot_results = st.checkbox("plot_results", value=True)
        use_checkpoints = st.checkbox("use_checkpoints", value=True)
        pretrained = st.checkbox("pretrained (reuse checkpoints)", value=False)
        checkpoint_dir = st.text_input("checkpoint_dir", value="checkpoints")

    with col3:
        enable_gnn = st.checkbox("enable_gnn", value=True)
        enable_gnn_latent = st.checkbox("enable_gnn_latent", value=True)
        gnn_epochs = st.number_input("gnn_epochs (optional)", 0, 5000, 0, 10)
        gnn_epochs_val = None if gnn_epochs == 0 else int(gnn_epochs)
        gnn_batch_size = st.number_input("gnn_batch_size (optional)", 0, 8192, 0, 32)
        gnn_batch_size_val = None if gnn_batch_size == 0 else int(gnn_batch_size)
        gnn_hidden_dim = st.number_input("gnn_hidden_dim", 16, 1024, 128, 16)
        gnn_dropout = st.number_input("gnn_dropout", 0.0, 0.9, 0.1, 0.05)
        gnn_neighbor_source = st.selectbox("gnn_neighbor_source", ["both", "expression", "latent"], index=0)
        gnn_attention = st.checkbox("gnn_attention", value=True)
        gnn_gate = st.checkbox("gnn_gate", value=True)

    st.subheader("Refinement (Transformer)")
    col4, col5, col6 = st.columns(3)
    with col4:
        enable_transformer = st.checkbox("enable_transformer_refinement", value=True)
        stream_embed = st.selectbox("stream_embed", ["umap", "pca"], index=0)
        transformer_epochs = st.number_input("transformer_epochs", 1, 200, 15, 1)
        transformer_hidden_dim = st.number_input("transformer_hidden_dim", 32, 1024, 256, 16)
        transformer_layers = st.number_input("transformer_layers", 1, 12, 3, 1)
        transformer_heads = st.number_input("transformer_heads", 1, 16, 8, 1)
        transformer_dropout = st.number_input("transformer_dropout", 0.0, 0.9, 0.1, 0.05)

    with col5:
        transformer_batch_size = st.number_input("transformer_batch_size", 1, 8192, 128, 32)
        transformer_lr = st.number_input("transformer_lr", 1e-6, 1e-2, 1e-3, format="%.6f")
        transformer_max_neighbors = st.number_input("transformer_max_neighbors", 1, 64, 8, 1)
        transformer_neighbor_max_distance = st.number_input("transformer_neighbor_max_distance", 0.1, 50.0, 4.0, 0.1)
        transformer_weight_alignment = st.number_input("weight_alignment", 0.0, 5.0, 1.0, 0.05)
        transformer_weight_smooth = st.number_input("weight_smooth", 0.0, 5.0, 0.1, 0.05)
        transformer_weight_direction = st.number_input("weight_direction", 0.0, 5.0, 0.7, 0.05)
        transformer_weight_supervised = st.number_input("weight_supervised", 0.0, 5.0, 0.5, 0.05)

    with col6:
        transformer_weight_celltype = st.number_input("weight_celltype", 0.0, 5.0, 0.5, 0.05)
        transformer_weight_celltype_dir = st.number_input("weight_celltype_dir", 0.0, 5.0, 0.35, 0.05)
        transformer_weight_celltype_mag = st.number_input("weight_celltype_mag", 0.0, 5.0, 0.5, 0.05)
        transformer_aux_cluster_loss_weight = st.number_input("aux_cluster_loss_weight", 0.0, 5.0, 0.2, 0.05)
        velocity_laplacian_weight = st.number_input("velocity_laplacian_weight", 0.0, 1.0, 0.05, 0.01)
        velocity_angle_weight = st.number_input("velocity_angle_weight", 0.0, 1.0, 0.02, 0.01)
        gnn_continuity_weight = st.number_input("gnn_continuity_weight", 0.0, 2.0, 0.0, 0.05)
        gnn_continuity_horizon = st.number_input("gnn_continuity_horizon", 0.1, 5.0, 1.0, 0.1)

    st.subheader("Graph edges")
    use_paga_for_refinements = st.checkbox("use_paga_for_refinements", value=False)

    st.subheader("TIvelo guidance (optional)")
    col7, col8, col9 = st.columns(3)
    with col7:
        transformer_use_tivelo = st.checkbox("transformer_use_tivelo", value=False)
        transformer_tivelo_threshold = st.number_input("transformer_tivelo_threshold", 0.0, 2.0, 0.1, 0.05)
        transformer_tivelo_threshold_trans = st.number_input("transformer_tivelo_threshold_trans", 0.0, 5.0, 1.0, 0.1)
        tivelo_prior_strength = st.number_input("tivelo_prior_strength", 0.0, 1.0, 0.4, 0.05)
    with col8:
        tivelo_tree_gene = st.text_input("tivelo_tree_gene", value="Cplx2")
        tivelo_epochs = st.number_input("tivelo_epochs", 1, 500, 100, 10)
        tivelo_batch_size = st.number_input("tivelo_batch_size", 16, 8192, 1024, 32)
        tivelo_loss_fun = st.selectbox("tivelo_loss_fun", ["mse", "cos"], index=0)
    with col9:
        tivelo_alpha1 = st.number_input("tivelo_alpha1", 0.0, 5.0, 1.0, 0.05)
        tivelo_alpha2 = st.number_input("tivelo_alpha2", 0.0, 5.0, 0.1, 0.05)
        tivelo_only_spliced = st.checkbox("tivelo_only_spliced", value=False)
        tivelo_constrain = st.checkbox("tivelo_constrain", value=True)
        tivelo_filter_genes = st.checkbox("tivelo_filter_genes", value=True)

    st.divider()
    st.subheader("Weights & Biases")
    colw1, colw2 = st.columns([1, 1])
    with colw1:
        wandb_enabled = st.checkbox("Enable W&B logging", value=True)
        wandb_entity = st.text_input("wandb_entity", value="")
        wandb_project = st.text_input("wandb_project", value="RNA-Velocity")
        wandb_group = st.text_input("wandb_run_group", value="ui")
    with colw2:
        run_name = st.text_input("wandb_run_name", value=f"{datasets[0] if datasets else 'run'}-ui")
        run_id = st.text_input("wandb_run_id", value=uuid.uuid4().hex[:8])
        st.caption("We set WANDB_RUN_ID/WANDB_NAME at submission time so you can open the run page immediately.")

    wandb_cfg = WandbConfig(
        enabled=wandb_enabled,
        entity=wandb_entity.strip(),
        project=wandb_project.strip(),
        group=wandb_group.strip(),
        run_name=run_name.strip(),
        run_id=run_id.strip(),
    )

    config = {
        "warmup_epochs": int(warmup_epochs),
        "total_epochs": int(total_epochs),
        "batch_size": int(batch_size),
        "latent_dim": int(latent_dim),
        "hidden_dim": int(hidden_dim),
        "num_workers": int(num_workers),
        "skip_preprocess": bool(skip_preprocess),
        "plot_results": bool(plot_results),
        "enable_scvelo_dynamic": bool(enable_scvelo_dynamic),
        "scvelo_n_jobs": int(scvelo_n_jobs),
        "enable_gnn": bool(enable_gnn),
        "enable_gnn_latent": bool(enable_gnn_latent),
        "gnn_epochs": gnn_epochs_val,
        "gnn_batch_size": gnn_batch_size_val,
        "gnn_hidden_dim": int(gnn_hidden_dim),
        "gnn_dropout": float(gnn_dropout),
        "gnn_neighbor_source": str(gnn_neighbor_source),
        "gnn_attention": bool(gnn_attention),
        "gnn_gate": bool(gnn_gate),
        "velocity_laplacian_weight": float(velocity_laplacian_weight),
        "velocity_angle_weight": float(velocity_angle_weight),
        "gnn_continuity_weight": float(gnn_continuity_weight),
        "gnn_continuity_horizon": float(gnn_continuity_horizon),
        "enable_transformer": bool(enable_transformer),
        "stream_embed": str(stream_embed),
        "transformer_epochs": int(transformer_epochs),
        "transformer_hidden_dim": int(transformer_hidden_dim),
        "transformer_layers": int(transformer_layers),
        "transformer_heads": int(transformer_heads),
        "transformer_dropout": float(transformer_dropout),
        "transformer_batch_size": int(transformer_batch_size),
        "transformer_lr": float(transformer_lr),
        "transformer_weight_alignment": float(transformer_weight_alignment),
        "transformer_weight_smooth": float(transformer_weight_smooth),
        "transformer_weight_direction": float(transformer_weight_direction),
        "transformer_weight_supervised": float(transformer_weight_supervised),
        "transformer_max_neighbors": int(transformer_max_neighbors),
        "transformer_neighbor_max_distance": float(transformer_neighbor_max_distance),
        "transformer_weight_celltype": float(transformer_weight_celltype),
        "transformer_weight_celltype_dir": float(transformer_weight_celltype_dir),
        "transformer_weight_celltype_mag": float(transformer_weight_celltype_mag),
        "transformer_aux_cluster_loss_weight": float(transformer_aux_cluster_loss_weight),
        "use_paga_for_refinements": bool(use_paga_for_refinements),
        "transformer_use_tivelo": bool(transformer_use_tivelo),
        "transformer_tivelo_threshold": float(transformer_tivelo_threshold),
        "transformer_tivelo_threshold_trans": float(transformer_tivelo_threshold_trans),
        "tivelo_prior_strength": float(tivelo_prior_strength),
        "tivelo_tree_gene": str(tivelo_tree_gene),
        "tivelo_epochs": int(tivelo_epochs),
        "tivelo_batch_size": int(tivelo_batch_size),
        "tivelo_loss_fun": str(tivelo_loss_fun),
        "tivelo_alpha1": float(tivelo_alpha1),
        "tivelo_alpha2": float(tivelo_alpha2),
        "tivelo_only_spliced": bool(tivelo_only_spliced),
        "tivelo_constrain": bool(tivelo_constrain),
        "tivelo_filter_genes": bool(tivelo_filter_genes),
        "use_checkpoints": bool(use_checkpoints),
        "pretrained": bool(pretrained),
        "checkpoint_dir": str(checkpoint_dir),
        "wandb_enabled": bool(wandb_cfg.enabled),
        "wandb_entity": wandb_cfg.entity,
        "wandb_project": wandb_cfg.project,
        "wandb_group": wandb_cfg.group,
    }

    runner_args = _build_runner_args(
        data_dir=data_dir,
        datasets=datasets,
        output_dir=output_dir,
        config=config,
    )

    env = {}
    if wandb_cfg.enabled:
        env["WANDB_RUN_ID"] = wandb_cfg.run_id
        env["WANDB_NAME"] = wandb_cfg.run_name
        # Avoid user-site package shadowing in cluster environments by default.
        env["PYTHONNOUSERSITE"] = "1"

    st.subheader("W&B link")
    if wandb_cfg.enabled:
        st.link_button("Open W&B run", wandb_cfg.run_url())
        st.code(wandb_cfg.run_path())
        st.caption("This link works once the job starts and calls wandb.init().")

    st.subheader("Command preview")
    if backend.startswith("RunAI"):
        submit_cmd = _build_runai_submit_cmd(
            job_name=job_name,
            cpus=int(cpus),
            memory=memory,
            gpus=int(gpus),
            conda_env=conda_env,
            working_dir=working_dir,
            env=env,
            runner_args=runner_args,
        )
        st.code(submit_cmd, language="bash")
        if st.button("Submit Run:AI job", type="primary"):
            proc = subprocess.run(submit_cmd, shell=True, capture_output=True, text=True)
            st.write("stdout:")
            st.code(proc.stdout)
            st.write("stderr:")
            st.code(proc.stderr)
            if proc.returncode == 0 and wandb_cfg.enabled:
                st.success("Job submitted. Redirecting to W&B…")
                st.components.v1.html(
                    f'<meta http-equiv="refresh" content="0; url={wandb_cfg.run_url()}">',
                    height=0,
                )
    else:
        st.code(" ".join(_q(x) for x in runner_args), language="bash")
        if st.button("Run locally (blocking)", type="primary"):
            env_local = os.environ.copy()
            env_local.update(env)
            proc = subprocess.run(runner_args, env=env_local, capture_output=True, text=True)
            st.write("stdout:")
            st.code(proc.stdout)
            st.write("stderr:")
            st.code(proc.stderr)

with tab_replot:
    st.subheader("Re-plot streamlines from W&B (no training)")
    run_path = st.text_input("W&B run path (ENTITY/PROJECT/RUN_ID)", value="")
    artifact_name = st.text_input("Artifact name", value="plot_bundle")
    dataset = st.text_input("Dataset name (must match registry)", value="dentate_gyrus")
    output_dir = st.text_input("Output dir", value="replot_outputs/ui")
    adata_path = st.text_input("Optional: adata-path to preserve specific UMAP", value="")
    figsize = st.text_input("figsize (W,H)", value="20,12")
    legend_right = st.number_input("legend-right", min_value=0.5, max_value=0.95, value=0.84, step=0.01)

    if st.button("Re-plot now", type="primary"):
        if not run_path.strip():
            st.error("Provide a W&B run path.")
        else:
            cmd = [
                sys.executable,
                "-m",
                "scvi.experimental.velovi_improvements.replot",
                "--wandb-run",
                run_path.strip(),
                "--wandb-artifact",
                artifact_name.strip(),
                "--dataset",
                dataset.strip(),
                "--output-dir",
                output_dir.strip(),
                "--figsize",
                figsize.strip(),
                "--legend-right",
                str(float(legend_right)),
            ]
            if adata_path.strip():
                cmd.extend(["--adata-path", adata_path.strip()])
            st.code(" ".join(_q(x) for x in cmd), language="bash")
            proc = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONNOUSERSITE": "1"})
            st.write("stdout:")
            st.code(proc.stdout)
            st.write("stderr:")
            st.code(proc.stderr)
            st.success(f"Done. Check: {output_dir}/velovi_{dataset}/")

