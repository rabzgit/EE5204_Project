"""UCI HAR (Human Activity Recognition Using Smartphones) loader.

Each of the 30 volunteers ("subjects") becomes one FL client, which gives a
natural non-IID split. 561 pre-computed features per window, 6 activity classes.

Official train/test split is kept: 21 train subjects are FL clients, the 9 test
subjects form the global test set. One train subject is held out as the
server's small public/auxiliary dataset (used for last-layer pretraining,
int8 range calibration, and as the attacker's prior).
"""
from __future__ import annotations

import io
import os
import urllib.request
import zipfile
from dataclasses import dataclass

import numpy as np

UCI_HAR_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)
N_FEATURES = 561
N_CLASSES = 6


@dataclass
class FedData:
    clients: dict[int, tuple[np.ndarray, np.ndarray]]  # subject -> (X, y)
    X_test: np.ndarray
    y_test: np.ndarray
    X_aux: np.ndarray  # server's public data
    y_aux: np.ndarray
    source: str  # "uci_har" or "synthetic"

    @property
    def X_pool(self) -> np.ndarray:
        """All client training samples (used as the re-identification candidate pool)."""
        return np.concatenate([X for X, _ in self.clients.values()])


def _find_root(base: str) -> str | None:
    for root, _dirs, files in os.walk(base):
        if "X_train.txt" in files and os.path.basename(root) == "train":
            return os.path.dirname(root)
    return None


def download_uci_har(data_dir: str) -> str:
    """Download + extract UCI HAR into data_dir. Returns the dataset root."""
    os.makedirs(data_dir, exist_ok=True)
    root = _find_root(data_dir)
    if root:
        return root
    print(f"Downloading UCI HAR from {UCI_HAR_URL} ...")
    blob = urllib.request.urlopen(UCI_HAR_URL, timeout=120).read()
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        zf.extractall(data_dir)
    # The archive may contain a nested "UCI HAR Dataset.zip"; extract any inner zips.
    for dirpath, _d, files in os.walk(data_dir):
        for f in files:
            if f.lower().endswith(".zip"):
                with zipfile.ZipFile(os.path.join(dirpath, f)) as zf:
                    zf.extractall(dirpath)
    root = _find_root(data_dir)
    if root is None:
        raise RuntimeError(f"Could not find train/X_train.txt after extracting into {data_dir}")
    return root


def _load_split(root: str, split: str):
    d = os.path.join(root, split)
    X = np.loadtxt(os.path.join(d, f"X_{split}.txt"), dtype=np.float32)
    y = np.loadtxt(os.path.join(d, f"y_{split}.txt"), dtype=np.int64) - 1  # 1..6 -> 0..5
    s = np.loadtxt(os.path.join(d, f"subject_{split}.txt"), dtype=np.int64)
    return X, y, s


def load_uci_har(data_dir: str = "data", aux_subject: int | None = None) -> FedData:
    root = download_uci_har(data_dir)
    Xtr, ytr, str_ = _load_split(root, "train")
    Xte, yte, _ = _load_split(root, "test")
    assert Xtr.shape[1] == N_FEATURES, Xtr.shape
    subjects = sorted(np.unique(str_).tolist())
    aux_subject = subjects[0] if aux_subject is None else aux_subject
    clients = {s: (Xtr[str_ == s], ytr[str_ == s]) for s in subjects if s != aux_subject}
    m = str_ == aux_subject
    return FedData(clients, Xte, yte, Xtr[m], ytr[m], "uci_har")


def make_synthetic(n_subjects: int = 22, per_subject: int = 300, n_test: int = 2000,
                   seed: int = 0) -> FedData:
    """Same shapes as UCI HAR, for smoke tests only. Numbers from it are NOT results."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 0.04, (N_CLASSES, N_FEATURES))

    def draw(n, shift):
        y = rng.integers(0, N_CLASSES, n)
        X = centers[y] + shift + rng.normal(0, 0.3, (n, N_FEATURES))
        return np.clip(X, -1, 1).astype(np.float32), y.astype(np.int64)

    shifts = rng.normal(0, 0.1, (n_subjects + 1, N_FEATURES))
    clients = {s: draw(per_subject, shifts[s]) for s in range(1, n_subjects)}
    X_aux, y_aux = draw(per_subject, shifts[0])
    X_test, y_test = draw(n_test, shifts[n_subjects])
    return FedData(clients, X_test, y_test, X_aux, y_aux, "synthetic")


def load(dataset: str, data_dir: str = "data", seed: int = 0) -> FedData:
    if dataset == "uci_har":
        return load_uci_har(data_dir)
    if dataset == "synthetic":
        return make_synthetic(seed=seed)
    raise ValueError(dataset)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Download UCI HAR")
    p.add_argument("--data-dir", default="data")
    a = p.parse_args()
    fd = load_uci_har(a.data_dir)
    n = sum(len(y) for _, y in fd.clients.values())
    print(f"OK: {len(fd.clients)} clients, {n} train samples, {len(fd.y_test)} test, {len(fd.y_aux)} aux")
