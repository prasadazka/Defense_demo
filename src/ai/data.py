"""
Dataset loading for training.

  1. Load the HDF5 file created by src/dataset/generate.py
  2. Split it into train / validation / test (70 / 15 / 15), stratified:
     every split has the same share of each class
  3. Wrap each split in a PyTorch Dataset + DataLoader (batches of images)

Data augmentation (training split only). Small random changes that keep the label valid,
so the AI sees more variety and does not memorise the training images:
  - Time shift   : roll the spectrogram along time (the recording can start at any moment)
  - Doppler flip : mirror the Doppler axis (same target flying away instead of towards us)
  - Noise        : add a little random noise

Track features (dataset v2 onwards): what a real radar knows besides the spectrogram.
  - speed : from the tracker (target followed over several seconds)
  - RCS   : from echo power and range (radar equation)
The dataset stores the TRUE values; here we add realistic MEASUREMENT ERRORS:
  speed error ~ 5 % (at least 2 m/s),  RCS error ~ 3 dB.
Training images get fresh random errors every time (augmentation); validation and
test get one fixed error per image, so their results are reproducible.
"""

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "processed" / "dataset_v2.h5"

SPEED_ERROR_FRACTION = 0.05
SPEED_ERROR_MIN = 2.0            # m/s
RCS_ERROR_DB = 3.0
N_FEATURES = 2


def measure_features(speed: np.ndarray, rcs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """True speed [m/s] and RCS [m^2] -> noisy measured features, scaled to roughly -1..1 for the network."""
    speed = np.atleast_1d(speed).astype(np.float64)
    rcs = np.atleast_1d(rcs).astype(np.float64)
    speed_err = np.maximum(SPEED_ERROR_MIN, SPEED_ERROR_FRACTION * speed)
    measured_speed = np.abs(speed + rng.normal(0, 1, speed.shape) * speed_err)
    measured_rcs_db = 10 * np.log10(rcs) + rng.normal(0, RCS_ERROR_DB, rcs.shape)
    return encode_features(measured_speed, measured_rcs_db)


def encode_features(speed: np.ndarray, rcs_db: np.ndarray) -> np.ndarray:
    """speed 0..500 m/s -> 0..0.9 (log scale);  RCS -30..+13 dBsm -> -1.5..0.65."""
    return np.stack([np.log10(speed + 1) / 3, rcs_db / 20], axis=-1).astype(np.float32)


@dataclass
class RadarDataset:
    images: np.ndarray          # (N, H, W) uint8
    labels: np.ndarray          # (N,) int
    meta: dict                  # per-sample metadata arrays (snr_db, cnr_db, ...)
    class_names: list[str]


def load_h5(path: Path = DEFAULT_DATASET) -> RadarDataset:
    with h5py.File(path, "r") as f:
        images = f["images"][:]
        labels = f["labels"][:].astype(np.int64)
        meta = {k: f[k][:] for k in f.keys() if k not in ("images", "labels")}
        class_names = [str(c) for c in f.attrs["class_names"]]
    return RadarDataset(images, labels, meta, class_names)


def stratified_split(labels: np.ndarray, fractions=(0.70, 0.15, 0.15), seed: int = 42) -> dict[str, np.ndarray]:
    """Indices for train / val / test, with the same class proportions in each split."""
    rng = np.random.default_rng(seed)
    splits = {"train": [], "val": [], "test": []}
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        n_train = int(round(fractions[0] * len(idx)))
        n_val = int(round(fractions[1] * len(idx)))
        splits["train"].append(idx[:n_train])
        splits["val"].append(idx[n_train:n_train + n_val])
        splits["test"].append(idx[n_train + n_val:])
    return {k: np.sort(np.concatenate(v)) for k, v in splits.items()}


class SpectrogramDataset(Dataset):
    """Returns (image (1,H,W), features (N_FEATURES,), label) for each sample."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, speed: np.ndarray | None = None,
                 rcs: np.ndarray | None = None, augment: bool = False, seed: int = 0):
        self.images = images
        self.labels = labels
        self.speed = speed
        self.rcs = rcs
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.has_features = speed is not None and rcs is not None
        if not self.has_features:
            self.fixed_features = np.zeros((len(labels), N_FEATURES), np.float32)   # old dataset: no features
        elif not augment:
            self.fixed_features = measure_features(speed, rcs, np.random.default_rng(seed + 1))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        x = self.images[i].astype(np.float32) / 255.0             # (H, W), 0..1
        if self.augment:
            x = np.roll(x, self.rng.integers(x.shape[1]), axis=1)  # time shift
            if self.rng.random() < 0.5:
                x = x[::-1, :]                                    # Doppler flip
            x = x + self.rng.normal(0, 0.02, x.shape).astype(np.float32)
            x = np.clip(x, 0, 1)
        if self.augment and self.has_features:
            f = measure_features(self.speed[i], self.rcs[i], self.rng)[0]   # fresh measurement error
        else:
            f = self.fixed_features[i]
        return torch.from_numpy(np.ascontiguousarray(x)[None]), torch.from_numpy(f), int(self.labels[i])


def paper_split(split_codes: np.ndarray) -> dict[str, np.ndarray]:
    """Use the split stored in the dataset (1 = train, 2 = val, 3 = test)."""
    return {name: np.flatnonzero(split_codes == code) for name, code in [("train", 1), ("val", 2), ("test", 3)]}


def measurement_split(meta: dict, labels: np.ndarray, fraction: float = 0.15, seed: int = 42) -> dict[str, np.ndarray]:
    """
    Strict split: whole MEASUREMENTS (recording sessions / flights) go to train, val or test.
    Segments of the same flight, recorded 100 ms apart, look almost identical; if they are
    spread over train and test, the test becomes too easy. Here the AI is tested only on
    flights it has never seen.

    Done per sub-class (e.g. each drone model, walking and running) so every sub-class
    appears in the test set when it has enough measurements:
      >= 3 measurements -> test, val and train;  2 -> test and train;  1 -> train only.
    """
    rng = np.random.default_rng(seed)
    meas = meta["measurement"]
    groups = meta["subclass"] if "subclass" in meta else labels
    splits = {"train": [], "val": [], "test": []}
    for g in np.unique(groups):
        in_group = groups == g
        ids = rng.permutation(np.unique(meas[in_group]))
        sizes = {m: np.sum(in_group & (meas == m)) for m in ids}
        total = sum(sizes.values())
        assigned = {"test": [], "val": []}
        pool = list(ids)
        for part in ("test", "val"):
            min_left = 1 if part == "val" else (2 if len(ids) >= 3 else 1)
            while pool and len(pool) > min_left and sum(sizes[m] for m in assigned[part]) < fraction * total:
                assigned[part].append(pool.pop(0))
            if len(ids) < 3 and part == "val":
                break
        for part in ("test", "val"):
            splits[part].append(np.flatnonzero(in_group & np.isin(meas, assigned[part])))
        splits["train"].append(np.flatnonzero(in_group & np.isin(meas, pool)))
    return {k: np.sort(np.concatenate(v)) for k, v in splits.items()}


def make_split(ds: RadarDataset, mode: str, seed: int) -> dict[str, np.ndarray]:
    if mode == "random":
        return stratified_split(ds.labels, seed=seed)
    if mode == "paper":
        return paper_split(ds.meta["split"])
    if mode == "measurement":
        return measurement_split(ds.meta, ds.labels, seed=seed)
    if mode == "all":                       # a separate test file: every image is test data
        none = np.array([], dtype=np.int64)
        return {"train": none, "val": none, "test": np.arange(len(ds.labels))}
    raise ValueError(f"unknown split mode: {mode}")


def limit_train_flights(train_idx: np.ndarray, meta: dict, labels: np.ndarray, n_flights: int,
                        seed: int = 42) -> np.ndarray:
    """
    Keep only n_flights training measurements per sub-class (e.g. 1 flight of each drone model,
    1 of each bird species...). Simulates "we have very little real data".
    """
    rng = np.random.default_rng(seed + 100)
    meas = meta["measurement"]
    groups = meta["subclass"] if "subclass" in meta else labels
    keep = []
    for g in np.unique(groups[train_idx]):
        idx = train_idx[groups[train_idx] == g]
        chosen = rng.permutation(np.unique(meas[idx]))[:n_flights]
        keep.append(idx[np.isin(meas[idx], chosen)])
    return np.sort(np.concatenate(keep))


def make_loaders(path: Path = DEFAULT_DATASET, batch_size: int = 64, seed: int = 42,
                 split_mode: str = "random", samples_per_epoch: int | None = None,
                 train_flights: int | None = None):
    """
    Returns (loaders dict, dataset, split indices).

    split_mode        : "random" (simulated data), "paper" (split stored in the file),
                        "measurement" (strict: whole recordings held out),
                        "all" (a separate test file: everything is test data)
    train_flights     : keep only this many training measurements per sub-class (little real data)
    samples_per_epoch : if given, the training loader draws this many samples per epoch,
                        CLASS-BALANCED (each class equally often). Needed for real data where
                        one class (drones) has 8x more samples than the others.
    """
    ds = load_h5(path)
    split = make_split(ds, split_mode, seed)
    if train_flights:
        split["train"] = limit_train_flights(split["train"], ds.meta, ds.labels, train_flights, seed)
    speed, rcs = ds.meta.get("speed"), ds.meta.get("rcs")
    loaders = {}
    for name, idx in split.items():
        is_train = name == "train"
        dataset = SpectrogramDataset(
            ds.images[idx], ds.labels[idx],
            speed=None if speed is None else speed[idx],
            rcs=None if rcs is None else rcs[idx],
            augment=is_train, seed=seed,
        )
        if is_train and samples_per_epoch:
            counts = np.bincount(ds.labels[idx], minlength=len(ds.class_names))
            weights = 1.0 / counts[ds.labels[idx]]
            sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), samples_per_epoch,
                                            replacement=True, generator=torch.Generator().manual_seed(seed))
            loaders[name] = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=0)
        else:
            loaders[name] = DataLoader(dataset, batch_size=batch_size, shuffle=is_train and len(idx) > 0,
                                       num_workers=0)
    return loaders, ds, split


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import sys

    loaders, ds, split = make_loaders(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATASET)
    print(f"Dataset : {len(ds.labels)} images {ds.images.shape[1:]}, classes = {ds.class_names}")
    print(f"Pixels  : min {ds.images.min()}, max {ds.images.max()}, mean {ds.images.mean():.1f}\n")

    print(f"{'split':<7}{'total':>7}" + "".join(f"{c:>12}" for c in ds.class_names))
    for name, idx in split.items():
        counts = np.bincount(ds.labels[idx], minlength=len(ds.class_names))
        print(f"{name:<7}{len(idx):>7}" + "".join(f"{n:>12}" for n in counts))

    overlap = set(split["train"]) & set(split["test"]) | set(split["train"]) & set(split["val"])
    print(f"\nOverlap between train and val/test: {len(overlap)} images (must be 0)")

    x, f, y = next(iter(loaders["train"]))
    print(f"One training batch: images {tuple(x.shape)} {x.dtype}, features {tuple(f.shape)}, "
          f"labels {tuple(y.shape)}")
    if "speed" in ds.meta:
        print("\nTrue speed and RCS per class (min .. max):")
        for c, cname in enumerate(ds.class_names):
            m = ds.labels == c
            print(f"  {cname:<11} speed {ds.meta['speed'][m].min():6.1f} .. {ds.meta['speed'][m].max():6.1f} m/s   "
                  f"RCS {ds.meta['rcs'][m].min():7.4f} .. {ds.meta['rcs'][m].max():6.2f} m^2")

    # Preview: original test images (top rows) and augmented training images (bottom rows)
    n = 6
    fig, axes = plt.subplots(2 * len(ds.class_names), n, figsize=(2 * n, 4 * len(ds.class_names)))
    plain = SpectrogramDataset(ds.images, ds.labels)
    aug = SpectrogramDataset(ds.images, ds.labels, augment=True, seed=1)
    for c, cname in enumerate(ds.class_names):
        idx = np.flatnonzero(ds.labels == c)[:n]
        for j, i in enumerate(idx):
            for r, (src, tag) in enumerate([(plain, "original"), (aug, "augmented")]):
                ax = axes[2 * c + r, j]
                ax.imshow(src[i][0][0].numpy(), aspect="auto", origin="lower", cmap="jet", vmin=0, vmax=1)
                ax.set_xticks([])
                ax.set_yticks([])
                if j == 0:
                    ax.set_ylabel(f"{cname}\n{tag}", fontsize=9)
    fig.suptitle("Dataset images as the AI sees them (128 x 128)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = PROJECT_ROOT / "outputs" / "figures" / "step2_dataset_samples.png"
    fig.savefig(out, dpi=90)
    print(f"Preview saved to {out}")
