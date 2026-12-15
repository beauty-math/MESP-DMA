# MESP-DMA

**Multi-Encoder Semantic Representations with Self-Paced Unlabeled-Pair Sampling for Drug–Microbe Association Prediction**

MESP-DMA learns associations from drug and microbe names. Four frozen language models supply the semantic features. The predictor uses its current scores to update the set of unlabeled training pairs after each eligible epoch.

<p align="center">
  <img src="Figure1.png" width="95%" alt="Overview of MESP-DMA">
</p>

The original vector workflow figure is also provided as [Figure1.pdf](Figure1.pdf).

## Algorithm

| Step | Implementation | Function |
|---|---|---|
| 1 | [Semantic extraction](scripts/extract_embeddings.py) | Encode names, pool non-padding tokens and L2-normalize each view |
| 2 | [Entity features](mesp_dma/features.py) | Concatenate four views and standardize drugs and microbes separately |
| 3 | [Predictor](mesp_dma/model.py) | Project each entity, refine with a shared BiLSTM and attention, then score pair interactions with an MLP |
| 4 | [Self-paced sampling](mesp_dma/sampling.py) | Exclude held-out pairs and sample without replacement using ten score bins |
| 5 | [Training](mesp_dma/training.py) | Alternate optimization and sampling, select checkpoints on validation average precision and evaluate frozen models |
| 6 | [Evaluation](mesp_dma/metrics.py) | Calculate ranking metrics and select fold-specific validation thresholds |

The default model uses identity adjacency. Only the Full controls use structural features. [Architecture and eight configurations](docs/MODEL_SPECIFICATION.md)

## Quick start

Run from the repository root with Python 3.12. The offline tests generate temporary vectors for the training test. No model download is needed for these checks.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python scripts/verify_checksums.py
python -m unittest discover -s tests -v
```

In Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`.

## Train MESP-DMA

```bash
python scripts/extract_embeddings.py --config configs/imdad.json
python main.py --config configs/imdad.json --output-dir runs/imdad
```

Extraction downloads the four encoders on first use. It writes vectors directly to `data/IMDAD/embeddings/`. Reduce `--batch-size` if GPU memory is limited. Training uses all five frozen folds by default. For a quick run after extraction, use `python main.py --folds 1 --epochs 2 --output-dir runs/quick`.

The source distribution includes three benchmark datasets and the fixed evaluation inputs. Embeddings, weights, logs, predictions and experiment outputs are generated locally and excluded from Git by default.

[Reproduction commands](docs/REPRODUCIBILITY.md) · [Data provenance](docs/DATA_PROVENANCE.md) · [Citation](CITATION.cff)

The project adapts the authors’ [MUSE-DMA codebase](https://github.com/beauty-math/MUSE-DMA/tree/870d4bc26076df2288013187578e193354d046e8). The [MIT license](LICENSE) covers code. Dataset and encoder terms apply separately.
