# Architecture and controls

The prompts are `drug compound: {name}` and `microbial species: {name}`. Extraction uses a 64-token limit, batch padding, masked mean pooling over the final hidden state and row L2 normalization. PubMedBERT, BioBERT, BioLinkBERT and BioMedLM contribute 768, 768, 768 and 2,560 features in order.

Drug and microbe matrices use separate column-wise standardization. BLB takes columns `1536:2304` after standardization. Entity-specific projections produce 320-dimensional ReLU states. Identity adjacency gives three copies of each state. Graph controls use local, one-hop and two-hop states. A shared BiLSTM with 160 units per direction, attention pooling, dropout, residual addition and layer normalization yield the final entity vectors.

The MLP scores the concatenation of drug, microbe, element-wise product and absolute difference through layers of width 1,280 → 320 → 160 → 1. A sigmoid converts logits to scores. The implementation preserves the original model's three inactive scoring alternatives and their initialization order.

| Feature set | Registered trainable | Active MLP path |
|---|---:|---:|
| Four encoders | 5,410,565 | 4,295,682 |
| BioLinkBERT only | 2,789,125 | 1,674,242 |

## Table S1

| CLI variant | Run ID | Inputs | Adjacency | Training pairs |
|---|---|---|---|---|
| MESP-DMA | A3 | Four encoders | Identity | Self-paced |
| MESP-Orig | A2 | Four encoders | Identity | Fixed |
| BLB-SP | B5 | BioLinkBERT | Identity | Self-paced |
| BLB-Orig | B4 | BioLinkBERT | Identity | Fixed |
| Full-Orig | A0 | Four encoders and structure | Graph | Fixed |
| Full-SP | A1 | Four encoders and structure | Graph | Self-paced |
| Full-IdAdj-SP | A6 | Four encoders and structure | Identity | Self-paced |
| Full-NoText-SP | A7 | Structure | Graph | Self-paced |

B4 and B5 share the downstream MESP-DMA architecture. Structure combines static similarity, training-positive interaction profiles and their Gaussian similarities. Fusion uses eight iterations and top-20 neighborhoods.

## Optimization and sampling

Initialization uses 20260707 plus the one-based fold identifier. Fixed and self-paced configurations within each architecture start with the same weights. Adam uses learning rate and weight decay 0.00005, dropout 0.30, gradient norm clipping at 5 and one full-batch BCE-with-logits update per epoch. Validation runs at epoch 1 and multiples of 10. The best validation average precision determines the checkpoint with patience 100 epochs.

Epoch 1 uses the frozen training CSV. The sampler excludes training positives and all validation and test IDs. After each eligible epoch e, ten equal-width bins span the observed score range. Each nonempty bin with mean score h has weight `1 / (h + tan(π e / (2 × 399)))`. The implementation uses float64 and begins at e = 1. Each bin receives the floor of its normalized share of N plus one, divided uniformly among its candidates. The candidate weights drive a draw of N distinct pairs without replacement. N equals the training-positive count. Equal scores or invalid weight sums trigger uniform sampling.

Updates precede the early-stopping check. Short runs retain the study schedule. Each fold records validation predictions, training curves, sampling diagnostics, checkpoint digest and resource measurements.
