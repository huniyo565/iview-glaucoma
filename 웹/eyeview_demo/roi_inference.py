"""Run the saved RETFound + FLAIR image-only pipelines on one baseline ROI."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import warnings

import joblib
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from safetensors import safe_open
import torch
from torch.nn import functional as F
from torchvision import models, transforms as T
from torchvision.transforms import functional as TF

MODEL_NAME = "RETFound + FLAIR · 영상 단독"
TRAINING_SCOPE = "기존 5개 fold 모델 점수의 평균 · 새 입력 시연"
THRESHOLD = 0.5
PROJECT_ROOT = Path(r"C:\Projects\GRAPE_Glaucoma")
MAX_IMAGE_BYTES = 8 * 1024 * 1024
FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
ANGLES = (0, -3, 3)

HEAD_RUN = Path("results/retfound_flair_baseline_vf_plr2_v1/run")
HEAD_MANIFEST_HASH = "6939796c9ef05dc57546055ce436f7f6a98ae4d89907c5e5d98f6eef9b450191"
FLAIR_RUN = Path("results/flair_roi_plr2_v1")
FLAIR_WEIGHT_HASH = "050334cd934fa3126435c202c41f493ca222fc3fe3ea9c50cf21f67c792a1440"
RETFOUND_RUN = Path("results/roi_rotation3deg_v1")
OFFICIAL = Path("models/retfound/official/RETFound")
CHECKPOINT = Path("models/retfound/RETFound_mae_natureCFP/RETFound_mae_natureCFP.pth")
RETFOUND_INPUTS = {
    CHECKPOINT: "e1e4f66a1b792eeb6e2efaf158f33be35c8255f36b3d17ed67cd5129da246485",
    OFFICIAL / "models_vit.py": "f5a91312fcbac14141405d24a92ac3a95e2573e98260bbd3c5b044792edd2f75",
    OFFICIAL / "util/datasets.py": "3047a886e305aa27ec22cdab29bdd7193a5ba2edf333ce8c167ca6de3ae57fc1",
    Path("src/smoke_test_retfound.py"): "5e49f34033ec3f7f7dfb6efbda42818cea62d8b7da650c230d804dd5fe341de5",
    Path("src/compare_roi_rotation3deg_v1.py"): "6605c2f3f58f43c9c5149bbbd1df136bf3ede5fdaa71928dcc93ec3e63d4ff8e",
}


class RoiInputError(ValueError):
    """A fixed, user-facing image validation message."""


def verified(path: Path, expected: str) -> Path:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise RuntimeError(f"Artifact SHA256 mismatch: {path}")
    return path


def load_manifest(path: Path, expected: str) -> dict:
    manifest = json.loads(verified(path, expected).read_text(encoding="utf-8-sig"))
    if manifest.get("complete") is not True:
        raise RuntimeError(f"Incomplete experiment: {path}")
    return manifest


def local_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"eyeview_project_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load local model code: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def decode_image(content: bytes, content_type: str) -> Image.Image:
    if not content or len(content) > MAX_IMAGE_BYTES:
        raise RoiInputError("8MB 이하의 이미지 파일 한 장을 선택해 주세요.")
    if content_type not in FORMATS:
        raise RoiInputError("JPG, PNG, WebP 이미지를 선택해 주세요.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(content), formats=[FORMATS[content_type]]) as image:
                if min(image.size) < 128 or max(image.size) > 4096:
                    raise RoiInputError("가로와 세로가 각각 128~4096픽셀인 ROI를 선택해 주세요.")
                if getattr(image, "n_frames", 1) != 1:
                    raise RoiInputError("여러 프레임이 들어 있는 파일은 단일 사진으로 저장해 주세요.")
                return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, Image.DecompressionBombWarning,
            OSError, SyntaxError, OverflowError, TypeError) as exc:
        raise RoiInputError("선택한 파일을 이미지로 읽을 수 없어요. 파일 형식과 상태를 확인해 주세요.") from exc


def flair_view(image: Image.Image, angle: int) -> torch.Tensor:
    # Match the archived FLAIR 2048-dimensional branch, including the original batch layout.
    if angle:
        image = TF.rotate(image, angle, interpolation=T.InterpolationMode.BILINEAR, fill=0)
    tensor = torch.from_numpy(np.array(image, dtype=np.float32) / 255.0).permute(2, 0, 1)
    height, width = tensor.shape[-2:]
    scale = max(height, width) / 512
    tensor = TF.resize(tensor, [int(height / scale), int(width / scale)], antialias=True)
    height, width = tensor.shape[-2:]
    return F.pad(tensor, (0, 512 - width, 0, 512 - height)).contiguous()


def load_flair(path: Path, device: torch.device):
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Identity()
    prefix = "vision_model.model."
    with safe_open(str(path), framework="pt", device="cpu") as stream:
        state = {key.removeprefix(prefix): stream.get_tensor(key)
                 for key in stream.keys() if key.startswith(prefix)}
    if len(state) != 318 or not all(torch.isfinite(value).all().item() for value in state.values()):
        raise RuntimeError("Incomplete FLAIR vision state.")
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


class RoiPredictor:
    def __init__(self, project_root: Path):
        root = project_root.resolve(strict=True)
        self.head_run = root / HEAD_RUN
        self.manifest = load_manifest(self.head_run / "manifest.json", HEAD_MANIFEST_HASH)
        self.heads = []
        for fold in range(5):
            name = f"image_concat_{fold}.joblib"
            # joblib can deserialize Python objects. Only the pinned study artifacts are accepted.
            head = joblib.load(verified(self.head_run / name, self.manifest["artifacts"][name]))
            if list(head.classes_) != [0, 1] or head.n_features_in_ != 3072:
                raise RuntimeError(f"Unexpected image-only classifier contract: fold {fold}")
            self.heads.append(head)
        for relative, digest in RETFOUND_INPUTS.items():
            verified(root / relative, digest)
        flair_weights = verified(root / FLAIR_RUN / "weights/model.safetensors", FLAIR_WEIGHT_HASH)
        official_loader = local_module(root / "src/smoke_test_retfound.py")
        self.make_tensor = local_module(root / "src/compare_roi_rotation3deg_v1.py").make_tensor
        self.retfound, _, self.device, _ = official_loader.setup_encoder({
            "_root": root, "seed": 42, "device": "auto",
            "official_root": OFFICIAL, "checkpoint": CHECKPOINT,
        })
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.flair = load_flair(flair_weights, self.device)

    def features(self, image: Image.Image) -> np.ndarray:
        ret_input = self.make_tensor(image, 0).unsqueeze(0).to(self.device)
        flair_input = torch.stack([flair_view(image, angle) for angle in ANGLES]).to(self.device)
        with torch.inference_mode():
            autocast = torch.autocast("cuda", dtype=torch.float16) if self.device.type == "cuda" else nullcontext()
            with autocast:
                ret = self.retfound.forward_features(ret_input)
            if ret.ndim == 3 and ret.shape[1] == 1:
                ret = ret[:, 0]
            # The archived experiment uses the raw 2048-d vector of the original view.
            flair = self.flair(flair_input)
            if ret.shape != (1, 1024) or flair.shape != (3, 2048):
                raise RuntimeError("Unexpected frozen-encoder feature shape.")
            values = torch.cat((ret.float(), flair[:1].float()), dim=1).cpu().numpy()
        if not np.isfinite(values).all():
            raise RuntimeError("Nonfinite ROI encoder feature.")
        return values

    def predict(self, image_bytes: bytes, content_type: str) -> float:
        with decode_image(image_bytes, content_type) as image:
            values = self.features(image)
        scores = [float(head.predict_proba(values)[0, 1]) for head in self.heads]
        if not all(math.isfinite(score) and 0 <= score <= 1 for score in scores):
            raise RuntimeError("Invalid progression score.")
        return float(np.mean(scores))


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_replay(root: Path) -> None:
    """Compare each fold against its archived image-only score, without fitting."""
    roi = RoiPredictor(root)
    published = read_csv(verified(roi.head_run / "oof.csv", roi.manifest["artifacts"]["oof.csv"]))
    scores = {row["eye_id"]: row for row in published if row["model"] == "image_concat"}
    split = read_csv(verified(root / "data/splits/plr2_group_5fold.csv",
                             "b5cd4d399d44aa6339dd334af0f46de08429628497d469eb65b1de792fcc2b33"))
    ret = np.load(verified(root / RETFOUND_RUN / "retfound_features_roi_rotation3deg_v1.npy",
                           "9e50742586bf06dfa0004e56cd19bedffbcdc945efbf0dac67ab44e04f9184db"),
                  allow_pickle=False)
    flair = np.load(verified(root / FLAIR_RUN / "flair2048.npy",
                             "4c9d20a25d97a82c6ad6f6f5c4658bfe75e9f3f82ebeb24c84e8e19428199dc8"),
                    allow_pickle=False)
    for fold in range(5):
        index, row = next((i, row) for i, row in enumerate(split)
                          if int(row["fold"]) == fold and row["label_plr2"] == "1")
        archived = scores[row["eye_id"]]
        if int(archived["fold"]) != fold:
            raise RuntimeError(f"Archived fold mismatch: {fold}")
        with Image.open(root / row["roi_image_path"]) as raw:
            with ImageOps.exif_transpose(raw).convert("RGB") as image:
                features = roi.features(image)
        cached = np.concatenate([ret[index, 0], flair[index, 0]])[None, :]
        np.testing.assert_allclose(features, cached, atol=1e-3, rtol=1e-3)
        score = float(roi.heads[fold].predict_proba(features)[0, 1])
        error = abs(score - float(archived["probability"]))
        if error > 1e-3:
            raise RuntimeError(f"Archived score replay mismatch: fold {fold}, delta={error:.6g}")
        print(f"Fold {fold}: max feature delta {np.max(np.abs(features - cached)):.6g}, score delta {error:.6g}",
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify live ROI features against five archived test eyes.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    verify_replay(parser.parse_args().project_root)
