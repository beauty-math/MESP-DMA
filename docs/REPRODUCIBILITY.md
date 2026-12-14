# Reproducing the experiments

Follow the installation steps in the [README](../README.md). Run all commands from the repository root.

## Prepare the inputs

```bash
python scripts/audit_data.py
python scripts/audit_splits.py
python scripts/rebuild_candidate_spaces.py
python scripts/extract_embeddings.py --config configs/imdad.json
python scripts/extract_embeddings.py --config configs/abiofilm.json
python scripts/extract_embeddings.py --config configs/mdad2470.json
```

The drug and microbe matrices for each encoder are saved under each dataset’s `embeddings/` directory. Leave them in place for training and external evaluation. The four model IDs are listed in [the extraction script](../scripts/extract_embeddings.py). Model weights are downloaded through Transformers. If downloads are interrupted, select individual encoders with `--models`.

## Train and evaluate

```bash
python main.py --config configs/imdad.json --variant all --output-dir runs/complete
python main.py --config configs/abiofilm.json --variant all --output-dir runs/complete
python main.py --config configs/mdad2470.json --variant all --output-dir runs/complete
python scripts/statistics_paper.py --runs runs/complete
python scripts/external.py --runs runs/complete --device cuda
python scripts/origin.py
```

Omit `--variant all` to train only MESP-DMA. Use a fresh output folder for each independent run. Each training command freezes the selected checkpoints before reading test labels. Separate stages with `--stage train` and `--stage evaluate` using the same options. The statistics script requires all eight configurations across the three datasets. It computes means, sample standard deviations, paired intervals and interactions. The interval calculation uses 20,000 matched-fold resamples with seed 20260707.

For external baseline comparisons, supply your own `--baselines file.csv` with columns `dataset,method,fold,aupr,auroc` and one row per dataset, method and one-based fold. Use the labels in [baseline provenance](baseline_provenance.csv). This option adds Table 2 and Table S2 with two-sided paired tests and Holm adjustment over eight methods per dataset and metric. External baseline training repositories and their scores are excluded.

The external evaluation script uses only the five MESP-DMA models for each relevant source. Use `--task transfer` for MDAD-2470 to aBiofilm or `--task ranking` for the IMDAD candidate universe. CPU inference is available with `--device cpu`. The separate origin classifier uses BioLinkBERT, five grouped folds and 2,000 pair-group bootstrap samples with seed 20260810.

The original matched training runs used Python 3.12.3, PyTorch 2.3.0, CUDA 12.1, NumPy 1.26.4 and scikit-learn 1.7.2. Re-extracted vectors and retraining may vary with encoder revisions, hardware and numerical libraries.
