"""Rebuild the local Eye View demo data from hash-pinned GRaPE evaluation outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
from pathlib import Path

from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


PROJECT_ROOT = Path(r"C:\Projects\GRAPE_Glaucoma")
DEMO_DIR = Path(__file__).resolve().parent
SPLIT = Path("data/splits/plr2_group_5fold.csv")
SPLIT_SHA256 = "b5cd4d399d44aa6339dd334af0f46de08429628497d469eb65b1de792fcc2b33"
ABLATION = Path("results/retfound_flair_vf_sorted59_ablation_plr2_v1/run")
VIEWMEAN = Path("results/retfound_flair_vf_viewmean_plr2_v1/run")
SOURCES = {
    ABLATION: (
        "50149a5674d8347d114abe833f44abdc3bddfe183501fd5fcb44a86d8b5c1549",
        "a10c10dce50e54f73efa59ba46755d51f87ffea9fd710ec5536957377dde9324",
    ),
    VIEWMEAN: (
        "e537691f342a37edec2101e1f37c795455d15c270576a445f71c136463727ae0",
        "39e897015e0925b622158aa79f30e9d5acba3475c493c2546418b478584f8eae",
    ),
}
MODELS = (
    ("image", "ROI 영상", ABLATION, "retfound_flair_image_only"),
    ("fusionOriginal", "ROI 영상 + 첫 방문 시야", VIEWMEAN, "separate_train_original_test"),
    (
        "fusionMean",
        "세 각도 영상 특징 평균 + 첫 방문 시야",
        VIEWMEAN,
        "separate_train_mean_feature_test",
    ),
)
THRESHOLD = 0.5
CASE_TYPES = ((1, 1), (1, 0), (0, 1), (0, 0))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def pinned_runs(root: Path) -> dict[Path, dict[str, list[dict[str, str]]]]:
    sources = {}
    for relative, (manifest_hash, score_hash) in SOURCES.items():
        folder = root / relative
        manifest = folder / "manifest.json"
        require(sha256(manifest) == manifest_hash, f"Manifest hash changed: {relative}")
        receipt = json.loads(manifest.read_text(encoding="utf-8-sig"))
        require(
            receipt["complete"] is True and int(receipt["oof_per_model"]) == 263,
            f"Unexpected completion record: {relative}",
        )
        artifacts = receipt["artifacts"]
        require(artifacts["oof.csv"] == score_hash, f"OOF hash receipt changed: {relative}")
        sources[relative] = {}
        filenames = ("oof.csv", "metrics.csv", "paired.csv") if relative == VIEWMEAN else ("oof.csv", "metrics.csv")
        for filename in filenames:
            path = folder / filename
            require(sha256(path) == artifacts[filename], f"Artifact hash changed: {path}")
            sources[relative][filename] = read_csv(path)
    return sources


def validated_split(root: Path) -> list[dict[str, str]]:
    path = root / SPLIT
    require(sha256(path) == SPLIT_SHA256, "The fixed patient-level split changed.")
    split = read_csv(path)
    require(len(split) == len({row["eye_id"] for row in split}) == 263, "Unexpected eye coverage.")
    fold_by_subject = {}
    for row in split:
        require(row["label_plr2"] in {"0", "1"}, "Unexpected label.")
        expected_fold = fold_by_subject.setdefault(row["subject_id"], row["fold"])
        require(row["fold"] == expected_fold, "A patient's eyes span more than one test fold.")
    require(len(fold_by_subject) == 144, "Unexpected patient coverage.")
    require(set(fold_by_subject.values()) == {"0", "1", "2", "3", "4"}, "Unexpected folds.")
    require(sum(row["label_plr2"] == "1" for row in split) == 40, "Unexpected progression count.")
    return split


def aligned_scores(
    scores: list[dict[str, str]], source_model: str, split: list[dict[str, str]]
) -> list[float]:
    matching = [row for row in scores if row["model"] == source_model]
    by_eye = {row["eye_id"]: row for row in matching}
    require(len(matching) == len(by_eye) == len(split), f"Unexpected OOF row count: {source_model}")
    values = []
    for eye in split:
        row = by_eye[eye["eye_id"]]
        require(
            all(row[field] == eye[field] for field in ("subject_id", "laterality", "fold"))
            and row["true_label"] == eye["label_plr2"],
            f"OOF identity mismatch: {source_model}",
        )
        score = float(row["probability"])
        require(math.isfinite(score) and 0.0 <= score <= 1.0, f"Invalid score: {source_model}")
        require(int(row["prediction"]) == int(score >= THRESHOLD), f"Threshold mismatch: {source_model}")
        values.append(score)
    return values


def metrics(labels: list[int], scores: list[float]) -> dict[str, float | int]:
    predicted = [int(score >= THRESHOLD) for score in scores]
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def jpeg_thumbnail(source: Path) -> bytes:
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((800, 800), Image.Resampling.LANCZOS)
        # Fresh image object deliberately carries only pixels.
        clean = Image.frombytes("RGB", image.size, image.tobytes())
        content = io.BytesIO()
        clean.save(content, "JPEG", quality=90, optimize=True)
    result = content.getvalue()
    with Image.open(io.BytesIO(result)) as image:
        require(not image.getexif(), "Exported thumbnail contains EXIF.")
        require(all(key.startswith("jfif") for key in image.info), "Unexpected thumbnail metadata.")
    return result


def build(root: Path) -> dict[Path, bytes]:
    split = validated_split(root)
    runs = pinned_runs(root)
    labels = [int(row["label_plr2"]) for row in split]
    model_metrics = []
    probabilities = {}
    for key, title, folder, name in MODELS:
        scores = aligned_scores(runs[folder]["oof.csv"], name, split)
        calculated = metrics(labels, scores)
        published = [row for row in runs[folder]["metrics.csv"] if row["model"] == name and row["fold"] == "pooled"]
        require(len(published) == 1, f"Missing or duplicate reported pooled metrics: {name}")
        require(
            all(math.isclose(value, float(published[0][metric]), rel_tol=0, abs_tol=1e-12)
                for metric, value in calculated.items()),
            f"Recomputed metrics differ: {name}",
        )
        model_metrics.append({"id": key, "label": title, **calculated})
        probabilities[key] = scores

    differences = {}
    for row in runs[VIEWMEAN]["paired.csv"]:
        if row["candidate"] == MODELS[2][3] and row["reference"] == MODELS[1][3]:
            differences[row["metric"]] = {
                "delta": float(row["delta"]), "low": float(row["ci_low"]), "high": float(row["ci_high"]),
                "draws": int(row["draws"]),
            }
    require(set(differences) == {"auroc", "ap"}, "Missing paired confidence intervals.")

    cases = []
    output = {}
    seen_subjects = set()
    roi_root = (root / "data/raw/ROI_images").resolve(strict=True)
    for alias, (truth, prediction) in zip("ABCD", CASE_TYPES, strict=True):
        scores = probabilities["fusionMean"]
        positions = [
            i for i, (label, score) in enumerate(zip(labels, scores, strict=True))
            if label == truth and (score >= THRESHOLD) == prediction
        ]
        require(bool(positions), f"Missing case category: {alias}")
        midpoint = statistics.median(scores[i] for i in positions)
        eligible = [i for i in positions if split[i]["subject_id"] not in seen_subjects]
        require(bool(eligible), f"No additional patient for case category: {alias}")
        selected = min(eligible, key=lambda i: (abs(scores[i] - midpoint), split[i]["eye_id"]))
        row = split[selected]
        seen_subjects.add(row["subject_id"])
        thumbnail = Path(row["roi_image_path"])
        if not thumbnail.is_absolute():
            thumbnail = root / thumbnail
        thumbnail = thumbnail.resolve(strict=True)
        require(thumbnail.is_relative_to(roi_root), "The demo thumbnail is outside the original ROI folder.")
        image_path = f"assets/case-{alias.lower()}.jpg"
        output[Path(image_path)] = jpeg_thumbnail(thumbnail)
        cases.append({
            "id": alias.lower(),
            "label": f"사례 {alias}",
            "side": {"OD": "우안", "OS": "좌안"}[row["laterality"]],
            "fold": int(row["fold"]),
            "image": image_path,
            "truth": truth,
            "scores": {key: scores[selected] for key, scores in probabilities.items()},
        })

    data = {
        "cohort": {"subjects": 144, "eyes": 263, "positives": 40, "negatives": 223, "folds": 5},
        "models": model_metrics,
        "cases": cases,
        "threshold": THRESHOLD,
        "pairedFeatureMeanVsOriginal": differences,
        "source": {"name": "GRaPE", "paper": "https://doi.org/10.1038/s41597-023-02424-4"},
    }
    output[Path("data.js")] = (
        "window.EYEVIEW_DATA = " + json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + ";\n"
    ).encode("utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--verify", action="store_true", help="Compare generated assets with local files.")
    args = parser.parse_args()
    files = build(args.project_root.resolve(strict=True))
    for relative, content in files.items():
        path = DEMO_DIR / relative
        if args.verify:
            require(path.read_bytes() == content, f"Demo asset changed: {relative}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    action = "Verified" if args.verify else "Wrote"
    print(f"{action} {len(files)} files: 4 real de-identified display cases, 3 models, 263 OOF eyes per model.")


if __name__ == "__main__":
    main()
