"""Small-data baseline for Kaggle's soil grain-size image competition.

The model makes one feature vector per soil sample by pooling descriptors from
all of that sample's photographs. It compares a training-mean baseline with a
small PCA + ridge-regression grid using leave-one-sample-out validation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
DIAMETERS = np.array([0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200.0])


def find_file(root: Path, names: tuple[str, ...]) -> Path:
    """Find a competition CSV by case-insensitive filename."""
    wanted = {n.casefold() for n in names}
    for path in root.rglob("*.csv"):
        if path.name.casefold() in wanted:
            return path
    raise FileNotFoundError(f"Could not find any of {', '.join(names)} under {root}")


def find_id_column(frame: pd.DataFrame) -> str:
    for col in frame.columns:
        if str(col).strip().casefold() in {"sample_id", "sample id", "id"}:
            return col
    return frame.columns[0]


def diameter_columns(frame: pd.DataFrame, id_col: str) -> list[str]:
    by_value = {}
    for col in frame.columns:
        if col == id_col:
            continue
        try:
            by_value[float(str(col).strip())] = col
        except ValueError:
            continue
    missing = [d for d in DIAMETERS if d not in by_value]
    if missing:
        raise ValueError(f"Label CSV is missing grain-size columns: {missing}. Found: {list(frame.columns)}")
    return [by_value[d] for d in DIAMETERS]


@dataclass(frozen=True)
class Camera:
    phone: str
    aliases: tuple[str, ...]
    reference_long_edge: int
    ppm: float


def normalize_name(value: str) -> str:
    text = str(value).casefold()
    for special, replacement in (("ü", "ue"), ("ä", "ae"), ("ö", "oe"), ("\ufffd", "ue")):
        text = text.replace(special, replacement)
    text = unicodedata.normalize("NFKD", text)
    return re.sub(r"[^a-z0-9]", "", text)


def load_cameras(path: Path) -> list[Camera]:
    frame = pd.read_csv(path)
    cameras = []
    for row in frame.itertuples(index=False):
        aliases = tuple({normalize_name(row.phone), normalize_name(row.camera)})
        cameras.append(Camera(row.phone, aliases, max(row.width, row.height), float(row.ppm)))
    return cameras


def read_groups(root: Path, ids: list[str], cameras: list[Camera]) -> dict[str, list[tuple[Path, Camera]]]:
    """Read camera + soil + numeric view names, including spaces and German umlauts."""
    names = {normalize_name(sid): sid for sid in ids}
    if len(names) != len(ids):
        raise ValueError("Each training and test ID must be unique after normalization.")
    groups = {sid: [] for sid in ids}
    # Longest prefix first: Motorola Edge is also a prefix of Motorola Edge 60 Fusion.
    prefixes = sorted(((alias, cam) for cam in cameras for alias in cam.aliases),
                      key=lambda pair: len(pair[0]), reverse=True)
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        unnumbered = re.sub(r"(?:\s*\(\d+\)|[_ ]\d+)$", "", path.stem)
        stem = normalize_name(unnumbered)
        match = next(((alias, cam) for alias, cam in prefixes if stem.startswith(alias)), None)
        if match is None:
            raise ValueError(f"Unknown camera in {path.name}")
        prefix, camera = match
        sid = names.get(stem[len(prefix):])
        if sid is None:
            raise ValueError(f"Unknown soil ID in {path.name}")
        groups[sid].append((path, camera))
    missing = [sid for sid, images in groups.items() if not images]
    if missing:
        raise ValueError(f"No photos found for {missing}. Extract the complete competition archive.")
    return groups


def crop_box(size: tuple[int, int], camera: Camera, crop_mode: str) -> tuple[int, int, int, int]:
    width, height = size
    ppm = camera.ppm
    if crop_mode == "adjusted":
        ppm *= max(size) / camera.reference_long_edge
    side = min(round(100 * ppm), width, height)
    left, top = (width - side) // 2, (height - side) // 2
    return left, top, left + side, top + side


def describe_image(path: Path, camera: Camera, crop_mode: str) -> np.ndarray:
    """Return a compact, dependency-light appearance and texture descriptor."""
    with Image.open(path) as source:
        box = crop_box(source.size, camera, crop_mode)
        rgb = source.crop(box).convert("RGB")
        rgb = rgb.resize((192, 192), Image.Resampling.LANCZOS)
        gray_img = rgb.convert("L")

        rgb_arr = np.asarray(rgb, dtype=np.float32) / 255.0
        gray = np.asarray(gray_img, dtype=np.float32) / 255.0

        pieces: list[float] = []
        # Color distributions capture mineral/soil color while being compact.
        for channel in range(3):
            values = rgb_arr[:, :, channel]
            pieces.extend([float(values.mean()), float(values.std())])
            pieces.extend(np.quantile(values, [0.1, 0.5, 0.9]).astype(float))
        hist, _ = np.histogram(gray, bins=8, range=(0, 1), density=True)
        pieces.extend(hist.astype(float).tolist())
        pieces.extend(np.quantile(gray, [0.1, 0.5, 0.9]).astype(float).tolist())

        # Multi-scale high-pass energy gives a rough texture/grain-size signal.
        for radius in (1, 2, 4, 8, 12):
            blurred = np.asarray(gray_img.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255.0
            detail = gray - blurred
            pieces.extend([float(np.mean(np.abs(detail))), float(np.std(detail))])

        # Edge and local contrast summaries.
        gx = np.diff(gray, axis=1, prepend=gray[:, :1])
        gy = np.diff(gray, axis=0, prepend=gray[:1, :])
        grad = np.hypot(gx, gy)
        pieces.extend(np.quantile(grad, [0.5, 0.75, 0.9, 0.98]).astype(float).tolist())
        pieces.append(float(np.mean(grad > 0.12)))

        # Radial Fourier energy bins summarize texture at several spatial scales.
        centered = gray - gray.mean()
        spectrum = np.abs(np.fft.fftshift(np.fft.fft2(centered))) ** 2
        yy, xx = np.indices(gray.shape)
        radius = np.sqrt((yy - 95.5) ** 2 + (xx - 95.5) ** 2)
        radial_bins = np.geomspace(1, 136, 9)
        for low, high in zip(radial_bins[:-1], radial_bins[1:]):
            mask = (radius >= low) & (radius < high)
            pieces.append(float(np.log1p(spectrum[mask].mean())) if np.any(mask) else 0.0)

        # Simple grayscale entropy, useful when images contain very different
        # amounts of fine texture. No learned image model is fitted on 24 labels.
        counts, _ = np.histogram(gray, bins=32, range=(0, 1))
        prob = counts / max(counts.sum(), 1)
        pieces.append(float(-(prob[prob > 0] * np.log(prob[prob > 0])).sum()))
        return np.asarray(pieces, dtype=np.float64)


def build_features(ids: list[str], groups: dict[str, list[tuple[Path, Camera]]], crop_mode: str) -> np.ndarray:
    rows = []
    for sid in ids:
        views = np.vstack([describe_image(path, camera, crop_mode) for path, camera in groups[sid]])
        rows.append(np.concatenate([views.mean(axis=0), views.std(axis=0), [np.log1p(len(views))]]))
    return np.vstack(rows)


def project_curve(curve: np.ndarray) -> np.ndarray:
    curve = np.clip(np.asarray(curve, dtype=float), 0.0, 100.0)
    curve = np.maximum.accumulate(curve)
    curve[-1] = 100.0
    return curve


def emd_by_soil(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Left-endpoint cumulative error, weighted by each log10 diameter interval."""
    return (np.abs(y_true - y_pred)[:, :-1] * np.diff(np.log10(DIAMETERS))).sum(axis=1)


GRID = tuple(product((2, 3, 5, 8, 12), (0.1, 1.0, 10.0, 100.0)))


def fitted_model(X: np.ndarray, y: np.ndarray, components: int, alpha: float):
    model = make_pipeline(StandardScaler(), PCA(n_components=components, svd_solver="full"), Ridge(alpha=alpha))
    return model.fit(X, y)


def leave_one_out_splits(n: int):
    for held in range(n):
        yield np.arange(n) != held, held


def tune(X: np.ndarray, y: np.ndarray) -> tuple[int, float]:
    """Inner leave-one-soil-out selection. The scaler and PCA see only the inner training soils."""
    candidates = []
    for components, alpha in GRID:
        if components > len(y) - 2:
            continue
        predictions = np.empty_like(y)
        for keep, held in leave_one_out_splits(len(y)):
            model = fitted_model(X[keep], y[keep], components, alpha)
            predictions[held] = project_curve(model.predict(X[[held]])[0])
        candidates.append((emd_by_soil(y, predictions).mean(), components, alpha))
    if not candidates:
        raise ValueError("Too few labelled soils for the PCA search.")
    _, components, alpha = min(candidates)
    return components, alpha


def validate_curves(values: np.ndarray):
    if (not np.isfinite(values).all() or (values < 0).any() or (values > 100).any()
            or (np.diff(values, axis=1) < 0).any() or (values[:, -1] != 100).any()):
        raise ValueError("Each curve must be finite, bounded in [0, 100], nondecreasing and end at 100.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Root of the extracted Kaggle dataset")
    parser.add_argument("--output", type=Path, default=Path("results/submission.csv"))
    parser.add_argument("--crop-mode", choices=("adjusted", "nominal"), default="adjusted",
                        help="Adjust calibration to stored dimensions, or reproduce the original crop")
    parser.add_argument("--cv-only", action="store_true", help="Write local validation files, skip test prediction")
    args = parser.parse_args()
    root, out_dir = args.data_dir, args.output.parent
    train = pd.read_csv(find_file(root, ("Training_labels_updated.csv", "train.csv")))
    template = pd.read_csv(find_file(root, ("sample_submission.csv",)))
    cameras = load_cameras(find_file(root, ("ppm_updated.csv", "ppm.csv")))
    train_id, test_id = find_id_column(train), find_id_column(template)
    cols, test_cols = diameter_columns(train, train_id), diameter_columns(template, test_id)
    train_ids, test_ids = train[train_id].tolist(), template[test_id].tolist()
    if list(template.columns) != [test_id, *test_cols]:
        raise ValueError("Unexpected sample_submission header.")
    groups = read_groups(root, train_ids + test_ids, cameras)
    y = train[cols].to_numpy(float)
    validate_curves(y)
    X = build_features(train_ids, groups, args.crop_mode)
    mean_pred, image_pred = np.empty_like(y), np.empty_like(y)
    choices = []
    for keep, held in leave_one_out_splits(len(y)):
        mean_pred[held] = project_curve(y[keep].mean(axis=0))
        params = tune(X[keep], y[keep])
        choices.append(params)
        model = fitted_model(X[keep], y[keep], *params)
        image_pred[held] = project_curve(model.predict(X[[held]])[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    validation = pd.DataFrame({"sample_id": train_ids})
    for j, col in enumerate(cols):
        validation[f"true_{col}"] = y[:, j]
        validation[f"mean_curve_{col}"] = mean_pred[:, j]
        validation[f"nested_image_{col}"] = image_pred[:, j]
    validation.to_csv(out_dir / "validation_predictions.csv", index=False)
    mean_errors, image_errors = emd_by_soil(y, mean_pred), emd_by_soil(y, image_pred)
    summary = pd.DataFrame({
        "sample_id": train_ids, "views": [len(groups[sid]) for sid in train_ids],
        "image_model_emd": image_errors, "mean_curve_emd": mean_errors,
        "image_model_better": image_errors < mean_errors,
        "pca_components": [c for c, _ in choices], "ridge_alpha": [a for _, a in choices],
    })
    summary.to_csv(out_dir / "validation_summary.csv", index=False)
    print(f"Crop mode: {args.crop_mode}. Local validation: {len(train_ids)} soils.")
    print(f"Mean-curve EMD: {mean_errors.mean():.4f}; image EMD: {image_errors.mean():.4f}")
    print(f"Image improves on {sum(image_errors < mean_errors)}/{len(y)} held-out soils.")
    if args.cv_only:
        return
    params = tune(X, y)
    print(f"Full-data model: PCA={params[0]}, Ridge alpha={params[1]:g}.")
    X_test = build_features(test_ids, groups, args.crop_mode)
    predictions = fitted_model(X, y, *params).predict(X_test)
    prediction_rows = np.vstack([project_curve(row) for row in predictions])
    validate_curves(prediction_rows)
    submission = pd.DataFrame(prediction_rows, columns=test_cols)
    submission.insert(0, test_id, test_ids)
    submission.to_csv(args.output, index=False)
    print(f"Wrote {len(submission)} test curves to {args.output}")


if __name__ == "__main__":
    # These many very small fits run efficiently with a single BLAS thread.
    with threadpool_limits(limits=1, user_api="blas"):
        main()
