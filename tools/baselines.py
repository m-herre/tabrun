"""Sanity models for the harness (not records):  python eval/run_eval.py <name> --train tools/baselines.py --out F

    prior       predicts the train class frequencies (expect r >> 1)
    kumo-small  released Kumo Tabular small weights in train.Model, one forward pass, no ensembling (expect r < 1;
                needs SDM_PATH; tasks with more than 10 classes fall back to the class prior)
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


class ClassPrior(torch.nn.Module):
    def predict(self, X_train, y_train, X_test, col_types, n_classes):
        freq = np.bincount(y_train, minlength=n_classes) + 1e-3
        return torch.from_numpy(np.log(freq / freq.sum())).float().expand(len(X_test), -1)


class Fallback(torch.nn.Module):
    def __init__(self, model, max_classes):
        super().__init__()
        self.model, self.max_classes, self.prior = model, max_classes, ClassPrior()

    def predict(self, X_train, y_train, X_test, col_types, n_classes):
        m = self.model if n_classes <= self.max_classes else self.prior
        return m.predict(X_train, y_train, X_test, col_types, n_classes)


def load_model(name: str, device: str = "cuda"):
    if name == "prior":
        return ClassPrior()
    assert name == "kumo-small", name
    from check_port import convert

    sys.path.insert(0, os.environ["SDM_PATH"])
    from sdm.models._huggingface import download_checkpoint

    from train import CONFIG, Model

    path = download_checkpoint(repo_id="nvidia/Kumo-Tabular", filename="small/classifier.pt", revision="v1.0.1",
                               config_filename="config.json")
    model = Model(**dict(CONFIG, num_classes=10))
    model.load_state_dict(convert(torch.load(path, map_location="cpu", weights_only=True)))
    return Fallback(model.to(device).eval(), 10)
