# Data provenance

Pair tables retain the original order with zero-based `drug_idx0` and `microbe_idx0`. Upstream IDs remain in canonical association files. Label 1 denotes a documented association. Label 0 denotes an unlabeled candidate, including historical files ending in `_neg.csv`.

| Dataset | Upstream source | Local directory |
|---|---|---|
| IMDAD | [PCMDA, mdd.rar](https://github.com/pingxuan-hlju/pcmda/tree/71ab13a4c619afa1c6287327760766b85138f72b) | `data/IMDAD` |
| aBiofilm | [SCSMDA, data/aBiofilm](https://github.com/Yue-Yuu/SCSMDA-master/tree/5562cb6cf629993c5b53b000fe0a53ca30e66456/data/aBiofilm) | `data/aBiofilm` |
| MDAD-2470 | [SCSMDA, data/MDAD](https://github.com/Yue-Yuu/SCSMDA-master/tree/5562cb6cf629993c5b53b000fe0a53ca30e66456/data/MDAD) | `data/MDAD2470` |

Source commits follow the original MUSE-DMA provenance records. The package includes names and edge lists needed by `scripts/prepare_data.py`. Static matrices in `static/` contain the numeric values converted to float32 as in the training loader, then losslessly compressed. IMDAD uses drug structure and fingerprint matrices and microbial ANI and gene matrices. The other datasets supply one similarity per entity type.

## Split verification

Training, training-positive, validation and test files match the 60 experiment digests in `data/split_checksums.csv`. Rebuild all nine roles per fold outside the frozen directories with these commands.

```bash
python scripts/audit_splits.py
python scripts/rebuild_imdad_splits.py data/IMDAD/raw/mdd runs/rebuilt/IMDAD
python scripts/rebuild_abiofilm_mdad_splits.py abiofilm data/aBiofilm/raw runs/rebuilt/aBiofilm
python scripts/rebuild_abiofilm_mdad_splits.py mdad2470 data/MDAD2470/raw runs/rebuilt/MDAD2470
python scripts/rebuild_candidate_spaces.py
```

The last command independently reconstructs degree-matched and shared candidate lists. Native uniform lists and the transfer target set are frozen inputs. The split audit writes all 135 fold hashes to `runs/audits/frozen_split_manifest.csv`.

## Semantic vectors

Generate the 24 NumPy matrices locally with the following encoders.

- [PubMedBERT](https://huggingface.co/microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext)
- [BioBERT](https://huggingface.co/dmis-lab/biobert-base-cased-v1.1)
- [BioLinkBERT](https://huggingface.co/michiyasunaga/BioLinkBERT-base)
- [BioMedLM](https://huggingface.co/stanford-crfm/BioMedLM)

See the [reproduction guide](REPRODUCIBILITY.md) for extraction commands. The original upstream terms apply to the datasets and language models. Please cite their originating studies.
