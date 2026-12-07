# dMaSIF pipeline

This repo is the whole project folder on the HPC: a vendored copy of dMaSIF plus the code we use to run it on our data.

```
dmasif/
├── dMaSIF/            # upstream dMaSIF + PyTorch 2 fixes; keep edits here minimal
├── src/               # our pipeline: fetch, manifest, extract, labels, probes
│   └── slurm/         # sbatch scripts + Apptainer definition (dmasif.def)
├── configs/datasets/  # dataset specs (selection + receptor input policy), tracked
├── datasets/          # built datasets from src/build_dataset.py (ignored, HPC only)
├── job_console/       # shared job-submission console (separate tool, ignored)
├── meta/              # dataset manifest from build_manifest.py (ignored, HPC only)
├── structures/        # raw structures              (ignored, HPC only)
├── systems/           # per-system folders          (ignored, HPC only)
├── feats/             # extracted dMaSIF features   (ignored, HPC only)
└── keops_cache/       # PyKeOps compiled kernels    (ignored, cache)
```

The upstream README is at `dMaSIF/README.md`.

## Environments

Rule of thumb: **pandas or rdkit -> the venv, torch -> the container.**

| Where | For | Defined by |
|---|---|---|
| `~/venvs/plinder` (CPU) | `build_manifest`, `manifest_csv`, `fetch_structures`, `build_dataset`, `labels`, `sanity`, `inspect_data`, `apo_pairs`, `ligand_features`, and the `prepare` modes of `test_encoder` / `probe_retrieval` / `train` | `envs/cpu-requirements.txt` |
| `dmasif_sandbox` container, GPU | `extract`, `probe_pocket`, `test_encoder smoke/overfit`, `apo_eval`, `probe_retrieval dump`, `region_sweep`, `train cache/train/eval` | `src/slurm/dmasif.def` |
| `dmasif_sandbox` container, **CPU is enough** | the self-tests: `chemotype.py`, `ligand_encoder.py`, `probe_retrieval.py selftest`, `train.py selftest` | same container |

Not conda `base`: nothing in the pipeline assumes it.

The self-tests need torch but no GPU, so they run on the login node. Pass
`OMP_NUM_THREADS` explicitly, because `--cleanenv` strips it:

```bash
module load apptainer
apptainer exec --cleanenv --env OMP_NUM_THREADS=8 $WORK/dmasif_sandbox python src/chemotype.py
```

`python src/chemotype.py --tables` checks the pharmacophore typing with numpy
alone, so it runs in either environment.

GPU jobs go through `src/slurm/*.sbatch`, which carry the right
`--nv --cleanenv --env KEOPS_CACHE_FOLDER=...` incantation; `$KEOPS_CACHE_FOLDER`
and `$PLINDER_DIR` must be set in the submitting shell.

## Building a dataset

A dataset is a spec in `configs/datasets/<name>.yaml`: which manifest rows to
keep, and which receptor input policy (`src/receptor_inputs.py`) decides what
goes into dMaSIF for each interaction.

```bash
python src/build_dataset.py configs/datasets/dataset_v1.yaml --dry_run      # attrition only
python src/build_dataset.py configs/datasets/dataset_v1.yaml --check_files  # writes datasets/dataset_v1/
```

Each build writes `provenance.json` with the git commit, manifest checksum and
per-step row counts. Commit before building so that commit describes the code.
