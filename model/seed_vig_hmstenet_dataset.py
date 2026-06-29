from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


WINDOWS_PER_EXPERIMENT = 885
SESSION_LENGTH = 177
DEFAULT_SEED_VIG_ROOT = Path(__file__).resolve().parents[2] / "data" / "SEED-VIG"


def _loadmat(path):
    try:
        from scipy.io import loadmat
    except ImportError as exc:
        raise ImportError("scipy is required to read SEED-VIG .mat files.") from exc
    return loadmat(path)


def perclos_to_class(perclos):
    values = torch.as_tensor(perclos, dtype=torch.float32)
    labels = torch.zeros_like(values, dtype=torch.long)
    labels = torch.where(values > 0.35, torch.ones_like(labels), labels)
    labels = torch.where(values > 0.70, torch.full_like(labels, 2), labels)
    return labels


@dataclass(frozen=True)
class SeedVIGPair:
    experiment_id: str
    subject_id: int
    eeg_path: Path
    eog_path: Path
    label_path: Path


@dataclass(frozen=True)
class SampleIndex:
    experiment_index: int
    start: int
    session_fold: int


def discover_seed_vig_pairs(root_path=DEFAULT_SEED_VIG_ROOT):
    root = Path(root_path)
    eeg_dir = root / "EEG_Feature_2Hz"
    eog_dir = root / "EOG_Feature"
    label_dir = root / "perclos_labels"
    for directory in (eeg_dir, eog_dir, label_dir):
        if not directory.exists():
            raise FileNotFoundError(f"Required SEED-VIG directory not found: {directory}")

    pairs = []
    for eeg_path in sorted(eeg_dir.glob("*.mat"), key=lambda item: item.name):
        eog_path = eog_dir / eeg_path.name
        label_path = label_dir / eeg_path.name
        missing = [str(path) for path in (eog_path, label_path) if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing paired files for {eeg_path.name}: {missing}")
        pairs.append(
            SeedVIGPair(
                experiment_id=eeg_path.stem,
                subject_id=int(eeg_path.stem.split("_", 1)[0]),
                eeg_path=eeg_path,
                eog_path=eog_path,
                label_path=label_path,
            )
        )
    return pairs


def _resize_last_axis(values, length):
    if values.shape[-1] == length:
        return values.astype(np.float32, copy=False)
    source = np.linspace(0.0, 1.0, values.shape[-1], dtype=np.float32)
    target = np.linspace(0.0, 1.0, length, dtype=np.float32)
    flat = values.reshape(-1, values.shape[-1])
    resized = np.stack([np.interp(target, source, row) for row in flat], axis=0)
    return resized.reshape(*values.shape[:-1], length).astype(np.float32)


def eeg_2hz_to_hmstenet_input(eeg_window):
    """Convert one SEED-VIG 2Hz EEG window [17, 25] to original HMS-TENet [3, 17, 16]."""
    eeg_window = np.asarray(eeg_window, dtype=np.float32)
    if eeg_window.shape != (17, 25):
        raise ValueError(f"Expected EEG window shape (17, 25), got {eeg_window.shape}")

    # Approximate alpha, beta, gamma groups from 2Hz spectral bins.
    band_slices = (slice(4, 7), slice(7, 15), slice(15, 25))
    bands = [_resize_last_axis(eeg_window[:, band_slice], 16) for band_slice in band_slices]
    return np.stack(bands, axis=0).astype(np.float32)


def load_seed_vig_experiment(pair, eeg_feature="de_LDS", eog_method="features_table_ica"):
    eeg_mat = _loadmat(pair.eeg_path)
    eog_mat = _loadmat(pair.eog_path)
    label_mat = _loadmat(pair.label_path)
    if eeg_feature not in eeg_mat:
        raise KeyError(f"{pair.eeg_path} does not contain {eeg_feature}")
    if eog_method not in eog_mat:
        raise KeyError(f"{pair.eog_path} does not contain {eog_method}")

    eeg = np.asarray(eeg_mat[eeg_feature], dtype=np.float32).transpose(1, 0, 2)
    eog = np.asarray(eog_mat[eog_method], dtype=np.float32)
    perclos = np.asarray(label_mat["perclos"], dtype=np.float32).reshape(-1)
    if eeg.shape != (WINDOWS_PER_EXPERIMENT, 17, 25):
        raise ValueError(f"{pair.experiment_id} EEG shape mismatch: {eeg.shape}")
    if eog.shape != (WINDOWS_PER_EXPERIMENT, 36):
        raise ValueError(f"{pair.experiment_id} EOG shape mismatch: {eog.shape}")
    if perclos.shape != (WINDOWS_PER_EXPERIMENT,):
        raise ValueError(f"{pair.experiment_id} PERCLOS shape mismatch: {perclos.shape}")

    hmstenet_eeg = np.stack([eeg_2hz_to_hmstenet_input(window) for window in eeg], axis=0)
    return {
        "eeg": torch.from_numpy(hmstenet_eeg),
        "eog": torch.from_numpy(eog),
        "perclos": torch.from_numpy(np.clip(perclos, 0.0, 1.0)),
    }


def _allowed(subject_id, session_fold, split, split_strategy, fold, all_subjects):
    if split == "all":
        return True
    if split_strategy == "within_experiment_5fold":
        is_test = session_fold == fold
    elif split_strategy == "group_subject":
        is_test = subject_id in set(all_subjects[fold::5])
    else:
        raise ValueError("split_strategy must be within_experiment_5fold or group_subject")
    if split == "test":
        return is_test
    if split == "train":
        return not is_test
    raise ValueError("split must be all, train, or test")


class SeedVIGHMSTENetDataset(Dataset):
    """SEED-VIG adapter for the original single-window HMS-TENet model."""

    def __init__(
        self,
        root_path=DEFAULT_SEED_VIG_ROOT,
        split="all",
        fold=0,
        sequence_length=8,
        split_strategy="within_experiment_5fold",
        eeg_feature="de_LDS",
        eog_method="features_table_ica",
    ):
        if sequence_length < 1:
            raise ValueError("sequence_length must be positive")
        if fold < 0 or fold > 4:
            raise ValueError("fold must be in [0, 4]")
        self.root_path = Path(root_path)
        self.split = split
        self.fold = int(fold)
        self.sequence_length = int(sequence_length)
        self.split_strategy = split_strategy
        self.pairs = discover_seed_vig_pairs(self.root_path)
        self.all_subjects = sorted({pair.subject_id for pair in self.pairs})
        self.experiments = [
            load_seed_vig_experiment(pair, eeg_feature=eeg_feature, eog_method=eog_method)
            for pair in self.pairs
        ]
        self.index = self._build_index()

    def _build_index(self):
        index = []
        for experiment_index, pair in enumerate(self.pairs):
            for session_fold in range(5):
                session_start = session_fold * SESSION_LENGTH
                session_stop = session_start + SESSION_LENGTH
                last_start = session_stop - self.sequence_length
                if last_start < session_start:
                    continue
                if not _allowed(
                    pair.subject_id,
                    session_fold,
                    self.split,
                    self.split_strategy,
                    self.fold,
                    self.all_subjects,
                ):
                    continue
                for start in range(session_start, last_start + 1):
                    index.append(SampleIndex(experiment_index, start, session_fold))
        return index

    def __len__(self):
        return len(self.index)

    def __getitem__(self, item):
        sample_index = self.index[item]
        experiment = self.experiments[sample_index.experiment_index]
        pair = self.pairs[sample_index.experiment_index]
        window = sample_index.start + self.sequence_length - 1
        perclos = experiment["perclos"][window].float()
        label = perclos_to_class(perclos)
        return {
            "eeg": experiment["eeg"][window].float(),
            "eog": experiment["eog"][window].float(),
            "label": label.long(),
            "perclos": perclos,
            "subject_id": torch.tensor(pair.subject_id, dtype=torch.long),
            "session_fold": torch.tensor(sample_index.session_fold, dtype=torch.long),
            "window_index": torch.tensor(window, dtype=torch.long),
            "experiment_id": pair.experiment_id,
        }
