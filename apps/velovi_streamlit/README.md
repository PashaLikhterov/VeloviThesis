# veloVI Improvements UI (Streamlit)

This is a lightweight Streamlit UI to submit long-running `veloVI improvements` runs (runner + benchmarks) with
parameter selection, and jump directly to the corresponding W&B run page.

It supports:

- Submitting runs via `runai-bgu submit cmd` (recommended for long jobs)
- Running locally via `subprocess` (useful for quick sanity checks)
- Re-plotting streamlines from an existing W&B run (using the logged `plot_bundle` artifact)

## Run

From the repo root:

```bash
pip install streamlit
streamlit run apps/velovi_streamlit/app.py
```

## Notes

- For Run:AI submissions, the UI sets `WANDB_RUN_ID` and `WANDB_NAME` in the job command so you can open the W&B run
  page immediately (even while the job is still running).
- For cluster environments where `~/.cache/wandb` is not writable, use the built-in `replot` module which redirects
  W&B cache into your chosen output directory.

