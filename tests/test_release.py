"""Run offline with python -m unittest discover -s tests -v."""

import tempfile
import unittest
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import torch
from mesp_dma.data import load_config
from mesp_dma.model import MESPDMA
from mesp_dma.sampling import alpha_schedule, build_training_candidate_pool, select_unlabeled
from mesp_dma.training import train_one, evaluate, IDS
from mesp_dma.metrics import choose_threshold
from mesp_dma.transfer import normalize_name, transfer_representations
from scripts.statistics_paper import holm

ROOT = Path(__file__).resolve().parents[1]


class Protocol(unittest.TestCase):
    def test_architecture(self):
        for dim, count, active in [(4864, 5410565, 4295682), (768, 2789125, 1674242)]:
            net = MESPDMA(dim, dim)
            self.assertEqual(sum(p.numel() for p in net.parameters()), count)
            emb = net.encode(torch.randn(4, dim), torch.randn(3, dim), torch.eye(4), torch.eye(3))
            score = net(*emb, torch.tensor([[0, 1], [2, 2]]))
            self.assertEqual(tuple(score.shape), (2,))
            score.sum().backward()
            self.assertEqual(sum(p.numel() for p in net.parameters() if p.grad is not None), active)

    def test_sampler(self):
        pool = np.array([[0, i] for i in range(51)])

        def sample(p):
            return select_unlabeled(
                "scsmda_self_paced",
                pool,
                10,
                np.random.default_rng(8),
                epoch_index=1,
                n_epochs=400,
                candidate_scores=p,
            )

        p = np.linspace(0, 1, len(pool))
        pairs, diag = sample(p)
        np.testing.assert_array_equal(pairs, sample(p)[0])
        self.assertEqual(len(np.unique(pairs, axis=0)), 10)
        self.assertEqual(sum(diag.bin_populations), len(pool))
        self.assertEqual(sum(diag.bin_selected_count), 10)
        self.assertGreater(diag.bin_raw_weight[0], diag.bin_raw_weight[-1])
        self.assertGreater(alpha_schedule(399, 400), 1e16)
        self.assertEqual(sample(np.ones_like(p))[1].fallback, "equal_scores_uniform")
        for bad in [np.nan, -0.1, 1.1]:
            with self.assertRaises(ValueError):
                sample(np.full_like(p, bad))

    def test_all_pools(self):
        audit = pd.read_csv(ROOT / "data/split_checksums.csv")
        self.assertEqual(len(audit), 15)
        for row in audit.itertuples():
            key = row.dataset.replace("-", "")
            spec = load_config(ROOT / "configs" / (key.lower() + ".json"))
            directory = ROOT / "data" / key / "folds" / f"fold_{row.fold}"
            groups = []
            for role in ["train", "train_pos", "val", "test"]:
                p = directory / (role + ".csv")
                self.assertEqual(
                    hashlib.sha256(p.read_bytes()).hexdigest(), getattr(row, role + "_sha256")
                )
                if role != "train":
                    groups.append(pd.read_csv(p)[IDS].values)
            pool = build_training_candidate_pool(spec["n_drugs"], spec["n_microbes"], *groups)
            self.assertEqual(len(pool), row.n_pool)
            self.assertEqual(hashlib.sha256(pool.tobytes()).hexdigest(), row.pool_sha256)

    def test_threshold_and_holm(self):
        cut, _ = choose_threshold([1, 0, 0, 1], [0.9, 0.7, 0.5, 0.3])
        self.assertAlmostEqual(cut, 0.9)
        np.testing.assert_allclose(holm([0.02, 0.03, 0.001]), [0.04, 0.04, 0.003])

    def test_transfer(self):
        self.assertEqual(normalize_name(" A – B ").strip(), "a – b")
        a = np.eye(2, dtype=np.float32)
        out, flags = transfer_representations(a, a[::-1], a, ["A-B", "Y"], [" a - b ", "z"], k=1)
        np.testing.assert_array_equal(flags, [True, False])
        np.testing.assert_array_equal(out, a[[0, 0]])

    def test_training(self):
        spec = load_config(ROOT / "configs/imdad.json")
        # Reduce only the hidden dimension for this fast CPU test.
        spec.update(hidden=16, chunk_size=4096)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            # Deterministic test-only vectors allow the CPU smoke test to run offline.
            spec["embedding_dir"] = str(out / "vectors")
            (out / "vectors").mkdir()
            rng = np.random.default_rng(7)
            for entity in ["drug", "microbe"]:
                for key, width in zip(spec["text_keys"], [768, 768, 768, 2560]):
                    np.save(
                        out / "vectors" / f"{key}_{entity}.npy",
                        rng.standard_normal((spec[f"n_{entity}s"], width), dtype=np.float32),
                    )
            args = (ROOT / "data/IMDAD", spec, 1, "MESP-DMA", torch.device("cpu"), out)
            report = train_one(*args, 2)
            self.assertFalse(report["test_labels_loaded"])
            self.assertFalse((out / "test_predictions.csv").exists())
            bins = pd.read_csv(out / "sampling_bin_weights.csv")
            self.assertEqual(set(bins.source_epoch), {1})
            self.assertEqual(bins.selected_count.sum(), 1633)
            row = evaluate(*args)
            self.assertTrue(0 <= row["aupr"] <= 1)


if __name__ == "__main__":
    unittest.main()
