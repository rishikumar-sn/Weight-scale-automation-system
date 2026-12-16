from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

DEFAULT_TEXT_MODEL_ID = "google/siglip2-base-patch32-256"
DEFAULT_ONNX_MODEL = "siglip2-base-patch32-256_vision_encoder.sim.onnx"
DEFAULT_PROMPT_FILE = "jewelry_prompts.json"
DEFAULT_CACHE_FILE = "jewelry_text_embeddings_cache.npz"
DEFAULT_GALLERY_FILE = "jewelry_correction_gallery.npz"
DEFAULT_FOREIGN_PROMPT_FILE = "foreign_object_prompts.json"
DEFAULT_FOREIGN_CACHE_FILE = "foreign_object_text_embeddings_cache.npz"
GALLERY_THRESHOLD = 0.90
GALLERY_EXACT_MATCH_THRESHOLD = 0.975
GALLERY_DISAGREEMENT_MARGIN = 0.01
GALLERY_TOP_K = 5
WHITE_THRESHOLD = 245
EMPTY_BACKGROUND_RATIO = 0.98
STRONG_NON_JEWELRY_MAX_GOLD_SIMILARITY = 0.035
STRONG_NON_JEWELRY_MIN_MARGIN = 0.03
GREEN_DOMINANT_FOREGROUND_RATIO = 0.60
MIN_COLOR_GATE_FOREGROUND_PIXELS = 100
FOREGROUND_PADDING_RATIO = 0.12
SIMILARITY_SCALE = 100.0
PROMPT_EXPANSION_VERSION = "compact-test-bed-v2"
COMBINED_NECK_LABEL = "Chain / Necklace"
OTHER_GOLD_LABEL = "Other Gold Jewellery"
GOD_IDOL_SUBCLASS = "god_idol"
OTHER_GOLD_PROMPT_GROUPS = ("other_gold_god_idol", "other_gold_nameplate_pendant")
OTHER_GOLD_CONTROL_GROUPS = ("other_gold_ear_control", "other_gold_chain_control", "other_gold_coin_control")
OTHER_GOLD_MIN_MARGIN = 0.04
ROTATED_IDOL_MIN_MARGIN = 0.05
ROTATED_IDOL_ENTRY_SIMILARITY = 0.065
ROTATED_IDOL_MAX_CLASS_GAP = 0.06
IDOL_PROMPT_GROUP = OTHER_GOLD_PROMPT_GROUPS[0]
NOT_GOLD_LABEL = "Not Gold Jewelry"
GALLERY_CLASS_THRESHOLDS = {
    "Bangle": 0.90,
    "Bracelet": 0.92,
    COMBINED_NECK_LABEL: 0.90,
    "Mattal": 0.92,
    "Earrings / Nosepin": 0.91,
    "Finger Ring": 0.91,
    OTHER_GOLD_LABEL: 0.94,
    NOT_GOLD_LABEL: 0.94,
}
PRODUCTION_LABELS = {
    "bangle": "Bangle",
    "bracelet": "Bracelet",
    "chain / necklace": COMBINED_NECK_LABEL,
    "chain": COMBINED_NECK_LABEL,
    "necklace": COMBINED_NECK_LABEL,
    "dollar": COMBINED_NECK_LABEL,
    "dollar chain": COMBINED_NECK_LABEL,
    "haram": COMBINED_NECK_LABEL,
    "kasu mala": COMBINED_NECK_LABEL,
    "kasu malai": COMBINED_NECK_LABEL,
    "mangalsutra": COMBINED_NECK_LABEL,
    "pendant": COMBINED_NECK_LABEL,
    "pendant chain": COMBINED_NECK_LABEL,
    "mattal": "Mattal",
    "earing / jumkha": "Earrings / Nosepin",
    "earring / jumkha": "Earrings / Nosepin",
    "earrings / nosepin": "Earrings / Nosepin",
    "earring": "Earrings / Nosepin",
    "earrings": "Earrings / Nosepin",
    "nose pin": "Earrings / Nosepin",
    "nosepin": "Earrings / Nosepin",
    "nose ring": "Earrings / Nosepin",
    "finger ring": "Finger Ring",
    "ring": "Finger Ring",
    "baby jewellery": OTHER_GOLD_LABEL,
    "other gold jewellery": OTHER_GOLD_LABEL,
    "not gold jewelry": NOT_GOLD_LABEL,
    "not gold jewellery": NOT_GOLD_LABEL,
}
PRODUCT_CONTEXT_VARIANTS = (
    "",
    "laid flat on a plain white background on a table",
    "isolated studio product photo, not worn on the body",
)


@dataclass
class ScoreEntry:
    label: str
    similarity: float
    confidence: float


@dataclass(frozen=True)
class ClassPromptDefinition:
    label: str
    group: str
    prompts: list[str]


@dataclass
class PredictionResult:
    label: str
    confidence: float
    scores: list[ScoreEntry]
    image_path: str | None
    original_image: Image.Image
    cropped_image: Image.Image
    gallery_match: bool = False
    gallery_similarity: float = 0.0
    gallery_support: int = 0
    gallery_margin: float = 0.0
    is_gold_jewelry: bool = True
    gold_verification_reason: str = ""
    model_label: str = ""
    model_confidence: float = 0.0
    decision_source: str = "siglip"
    jewellery_subclass: dict[str, str] | None = None


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    norm = np.clip(norm, 1e-12, None)
    return vector / norm


def canonicalize_jewelry_label(label: str) -> str:
    cleaned = " ".join(str(label).split())
    return PRODUCTION_LABELS.get(cleaned.casefold(), cleaned)


@dataclass(frozen=True)
class GallerySearchResult:
    label: str | None
    similarity: float
    support: int = 0
    margin: float = 0.0


class CorrectionGallery:
    def __init__(self, gallery_path: Path) -> None:
        self.gallery_path = gallery_path
        self.embeddings: np.ndarray | None = None
        self.labels: list[str] = []
        self.load()

    def load(self) -> None:
        if self.gallery_path.exists():
            try:
                with np.load(self.gallery_path, allow_pickle=True) as data:
                    embeddings = np.asarray(data["embeddings"], dtype=np.float32)
                    original_labels = [str(label) for label in data["labels"].tolist()]
                    labels = [canonicalize_jewelry_label(label) for label in original_labels]

                if embeddings.size == 0:
                    self.embeddings = None
                    self.labels = []
                    return
                if embeddings.ndim == 1:
                    embeddings = embeddings[np.newaxis, :]
                if embeddings.ndim != 2 or embeddings.shape[0] != len(labels):
                    raise ValueError("Gallery embeddings and labels have incompatible shapes.")

                embeddings = _normalize_vector(embeddings)
                # Repeated confirmations of an almost identical crop must not
                # manufacture a false top-k consensus.
                keep: list[int] = []
                for index, (vector, label) in enumerate(zip(embeddings, labels, strict=False)):
                    duplicate = any(
                        labels[prior] == label and float(embeddings[prior] @ vector) >= 0.9995
                        for prior in keep
                    )
                    if not duplicate:
                        keep.append(index)
                self.embeddings = embeddings[keep]
                self.labels = [labels[index] for index in keep]
                if labels != original_labels or len(keep) != len(labels):
                    self.save()
            except Exception as exc:  # noqa: BLE001
                print(f"Failed to load correction gallery: {exc}")
                self.embeddings = None
                self.labels = []

    def save(self) -> None:
        if self.embeddings is not None:
            try:
                self.gallery_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(
                    self.gallery_path,
                    embeddings=self.embeddings,
                    labels=np.array(self.labels),
                )
            except Exception as exc:  # noqa: BLE001
                print(f"Failed to save correction gallery: {exc}")

    def add(self, embedding: np.ndarray, label: str, *, save: bool = True) -> None:
        normalized_label = canonicalize_jewelry_label(label)
        if not normalized_label:
            raise ValueError("Gallery label cannot be empty.")

        vector = np.asarray(embedding, dtype=np.float32)
        if vector.ndim == 2 and vector.shape[0] == 1:
            vector = vector[0]
        if vector.ndim != 1:
            raise ValueError("Gallery embedding must contain exactly one vector.")
        vector = _normalize_vector(vector)[np.newaxis, :]

        if (
            self.embeddings is not None
            and self.embeddings.size > 0
            and self.embeddings.shape[1] != vector.shape[1]
        ):
            raise ValueError("Gallery embedding dimension does not match existing entries.")

        # Avoid storing effectively identical examples of the same class.
        if self.embeddings is not None and len(self.labels) > 0:
            same_label = np.array([item == normalized_label for item in self.labels])
            if same_label.any() and float(np.max(self.embeddings[same_label] @ vector[0])) >= 0.9995:
                return

        if self.embeddings is None or self.embeddings.size == 0:
            self.embeddings = vector
        else:
            self.embeddings = np.vstack([self.embeddings, vector])
        self.labels.append(normalized_label)
        if save:
            self.save()

    def search(
        self,
        embedding: np.ndarray,
        threshold: float = GALLERY_THRESHOLD,
        expected_label: str | None = None,
    ) -> GallerySearchResult:
        if self.embeddings is None or len(self.labels) == 0:
            return GallerySearchResult(None, 0.0)

        vector = np.asarray(embedding, dtype=np.float32)
        if vector.ndim == 2 and vector.shape[0] == 1:
            vector = vector[0]
        if vector.ndim != 1 or vector.shape[0] != self.embeddings.shape[1]:
            raise ValueError("Query embedding dimension does not match the gallery.")
        vector = _normalize_vector(vector)

        similarities = self.embeddings @ vector
        order = np.argsort(similarities)[::-1]
        best_index = int(order[0])
        best_similarity = float(similarities[best_index])
        top_indices = order[: min(GALLERY_TOP_K, len(order))]
        votes: dict[str, list[float]] = {}
        for index in top_indices:
            votes.setdefault(self.labels[int(index)], []).append(float(similarities[int(index)]))
        ranked = sorted(
            votes.items(),
            key=lambda item: (sum(item[1]) / len(item[1]), max(item[1]), len(item[1])),
            reverse=True,
        )
        winner, winner_scores = ranked[0]
        winner_similarity = max(winner_scores)
        runner_score = max(ranked[1][1]) if len(ranked) > 1 else -1.0
        margin = winner_similarity - runner_score
        support = len(winner_scores)
        exact_match = best_similarity >= GALLERY_EXACT_MATCH_THRESHOLD
        class_threshold = max(threshold, GALLERY_CLASS_THRESHOLDS.get(winner, threshold))
        consensus_match = support >= 2 and winner_similarity >= class_threshold and margin >= 0.005
        disagrees = bool(expected_label and winner != canonicalize_jewelry_label(expected_label))
        if disagrees and not exact_match:
            consensus_match = bool(
                support >= 3
                and winner_similarity >= class_threshold + GALLERY_DISAGREEMENT_MARGIN
                and margin >= GALLERY_DISAGREEMENT_MARGIN
            )
        if exact_match:
            winner = self.labels[best_index]
            support = sum(1 for index in top_indices if self.labels[int(index)] == winner)
        if exact_match or consensus_match:
            return GallerySearchResult(winner, winner_similarity, support, margin)
        return GallerySearchResult(None, best_similarity, support, margin)


class JewelryZeroShotClassifier:
    def __init__(
        self,
        onnx_model_path: str | Path = DEFAULT_ONNX_MODEL,
        prompt_path: str | Path = DEFAULT_PROMPT_FILE,
        text_model_id: str = DEFAULT_TEXT_MODEL_ID,
        embedding_cache_path: str | Path = DEFAULT_CACHE_FILE,
        providers: list[str] | None = None,
        gallery_path: str | Path | None = None,
        foreign_embedding_cache_path: str | Path | None = None,
    ) -> None:
        self.base_dir = Path(__file__).resolve().parent
        self.onnx_model_path = self._resolve_path(onnx_model_path)
        self.prompt_path = self._resolve_path(prompt_path)
        self.embedding_cache_path = self._resolve_path(embedding_cache_path)
        self.gallery_path = self._resolve_path(gallery_path or DEFAULT_GALLERY_FILE)
        self.foreign_embedding_cache_path = self._resolve_path(
            foreign_embedding_cache_path or DEFAULT_FOREIGN_CACHE_FILE
        )
        self.text_model_id = text_model_id
        (
            self.group_prompt_config,
            self.class_prompt_definitions,
            self.prompt_config,
        ) = self._load_prompt_config()
        self.prompt_hash = self._build_prompt_hash()
        self.processor = self._load_processor()
        self.session = ort.InferenceSession(
            str(self.onnx_model_path),
            providers=["CPUExecutionProvider"],
        )
        self.embedding_output_index = self._find_embedding_output_index()
        (
            self.labels,
            self.text_embeddings,
            self.class_groups,
            self.group_labels,
            self.group_embeddings,
        ) = self._load_or_build_text_embeddings()
        self.other_gold_embeddings = {
            label: embedding
            for label, embedding in zip(self.group_labels, self.group_embeddings, strict=True)
            if label in OTHER_GOLD_PROMPT_GROUPS + OTHER_GOLD_CONTROL_GROUPS
        }
        if self.other_gold_embeddings:
            # Keep the existing category softmax and gold checks in their original prompt space.
            legacy_indices = [
                index for index, label in enumerate(self.group_labels)
                if label not in self.other_gold_embeddings
            ]
            self.group_embeddings = self.group_embeddings[legacy_indices]
            self.group_labels = [self.group_labels[index] for index in legacy_indices]
        self.group_index_by_label = {
            label: index for index, label in enumerate(self.group_labels)
        }
        self.group_to_class_indices = self._build_group_to_class_indices()
        self.gallery = self._make_gallery()
        self._load_foreign_object_embeddings()

    def _make_gallery(self) -> CorrectionGallery:
        return CorrectionGallery(self.gallery_path)

    def _load_foreign_object_embeddings(self) -> None:
        """Keep narrow foreign-object evidence separate from jewellery scores."""
        prompt_path = self.base_dir / DEFAULT_FOREIGN_PROMPT_FILE
        config = json.loads(prompt_path.read_text(encoding="utf-8"))
        self.foreign_object_definitions = config["objects"]
        payload = json.dumps(
            {"config": config, "model": self.text_model_id,
             "expansion": PROMPT_EXPANSION_VERSION,
             "object_names": list(self.foreign_object_definitions)},
            sort_keys=True,
        )
        fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        cache_path = self.foreign_embedding_cache_path
        if cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as cache:
                if str(cache["prompt_hash"].item()) == fingerprint:
                    self.foreign_object_embeddings = cache["embeddings"].astype(np.float32)
                    return
        model = self._load_text_model()
        model.eval()
        with torch.no_grad():
            self.foreign_object_embeddings = np.stack([
                self._encode_prompt_set(model, entry["prompts"])
                for entry in self.foreign_object_definitions.values()
            ])
        np.savez_compressed(
            cache_path, embeddings=self.foreign_object_embeddings,
            prompt_hash=np.array(fingerprint),
        )

    def _has_specific_foreign_object_evidence(
        self, image_embedding: np.ndarray,
    ) -> tuple[bool, str]:
        vectors = getattr(self, "foreign_object_embeddings", None)
        if vectors is None:
            return False, "no specific foreign-object evidence"
        embedding = image_embedding.flatten()
        similarities = embedding @ vectors.T
        jewellery_similarity = float(np.max(embedding @ self.text_embeddings.T))
        gold_similarity = self._group_similarity(embedding, "gold_verification")
        for (name, entry), similarity in zip(
            self.foreign_object_definitions.items(), similarities, strict=True,
        ):
            margin = float(similarity) - jewellery_similarity
            if (
                float(similarity) >= entry["min_similarity"]
                and margin >= entry["min_margin"]
                and gold_similarity < entry["max_gold_similarity"]
            ):
                return True, (
                    f"specific non-jewellery evidence: {name} "
                    f"(object={similarity:.3f}, jewellery={jewellery_similarity:.3f}, "
                    f"margin={margin:.3f}, gold={gold_similarity:.3f})"
                )
        return False, "no specific foreign-object evidence"

    def learn_correction(self, image_path: str | Path, label: str) -> None:
        path = Path(image_path)
        image = Image.open(path).convert("RGB")
        self.gallery.add(self.embedding_for_image(image), label)

    def embedding_for_image(self, image: Image.Image) -> np.ndarray:
        """Return the same normalized embedding used by production matching."""
        original = image.convert("RGB")
        cropped = self._crop_foreground(original)
        merged = (self._embed_image(original) + self._embed_image(cropped)) / 2.0
        return _normalize_vector(merged)

    def embedding_for_path(self, image_path: str | Path) -> np.ndarray:
        with Image.open(image_path) as image:
            return self.embedding_for_image(image)

    def check_non_jewelry(self, image: Image.Image) -> tuple[bool, str]:
        """Validate semantics from an untouched crop before mask isolation.

        Segmentation can turn solid boxes and cases into hollow outlines that
        resemble bangles. This check deliberately runs on natural camera pixels.
        """
        original = image.convert("RGB")
        if self._check_background_empty(original):
            return True, "empty background"
        embedding = self.embedding_for_image(original)
        return self._has_strong_non_jewelry_evidence(embedding)

    def _resolve_path(self, value: str | Path) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        return self.base_dir / path

    def _load_prompt_config(
        self,
    ) -> tuple[
        dict[str, list[str]],
        list[ClassPromptDefinition],
        dict[str, Any],
    ]:
        with self.prompt_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        if not config:
            raise ValueError("Prompt configuration is empty.")

        if "classes" not in config:
            class_definitions = [
                ClassPromptDefinition(
                    label=str(label),
                    group="default",
                    prompts=list(prompts),
                )
                for label, prompts in config.items()
            ]
            normalized = {
                "groups": {},
                "classes": {
                    definition.label: {
                        "group": definition.group,
                        "prompts": definition.prompts,
                    }
                    for definition in class_definitions
                },
            }
            return {}, class_definitions, normalized

        group_prompt_config = {
            str(group): list(prompts)
            for group, prompts in config.get("groups", {}).items()
        }
        class_definitions: list[ClassPromptDefinition] = []
        for label, entry in config["classes"].items():
            if isinstance(entry, list):
                prompts = list(entry)
                group = "default"
            else:
                prompts = list(entry["prompts"])
                group = str(entry.get("group", "default"))
            class_definitions.append(
                ClassPromptDefinition(
                    label=str(label),
                    group=group,
                    prompts=prompts,
                )
            )

        normalized = {
            "groups": group_prompt_config,
            "classes": {
                definition.label: {
                    "group": definition.group,
                    "prompts": definition.prompts,
                }
                for definition in class_definitions
            },
        }
        return group_prompt_config, class_definitions, normalized

    def _build_prompt_hash(self) -> str:
        canonical = json.dumps(
            {
                "prompt_config": self.prompt_config,
                "prompt_expansion_version": PROMPT_EXPANSION_VERSION,
            },
            sort_keys=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _load_processor(self):
        try:
            return AutoProcessor.from_pretrained(
                self.text_model_id,
                local_files_only=True,
            )
        except Exception:  # noqa: BLE001
            return AutoProcessor.from_pretrained(self.text_model_id)

    def _load_text_model(self):
        try:
            return AutoModel.from_pretrained(
                self.text_model_id,
                local_files_only=True,
            )
        except Exception:  # noqa: BLE001
            return AutoModel.from_pretrained(self.text_model_id)

    def _find_embedding_output_index(self) -> int:
        outputs = self.session.get_outputs()
        for index, output in enumerate(outputs):
            shape = output.shape
            if len(shape) == 2 and shape[-1] == 768:
                return index
        return len(outputs) - 1

    def _load_or_build_text_embeddings(
        self,
    ) -> tuple[list[str], np.ndarray, list[str], list[str], np.ndarray]:
        if self.embedding_cache_path.exists():
            with np.load(self.embedding_cache_path, allow_pickle=True) as cache:
                cached_model_id = str(cache["text_model_id"][0])
                cached_prompt_hash = str(cache["prompt_hash"][0])
                if (
                    cached_model_id == self.text_model_id
                    and cached_prompt_hash == self.prompt_hash
                ):
                    labels = [str(item) for item in cache["labels"].tolist()]
                    embeddings = cache["embeddings"].astype(np.float32)
                    if "class_groups" in cache:
                        class_groups = [
                            str(item) for item in cache["class_groups"].tolist()
                        ]
                    else:
                        class_groups = []
                    if "group_labels" in cache:
                        group_labels = [
                            str(item) for item in cache["group_labels"].tolist()
                        ]
                    else:
                        group_labels = []
                    if "group_embeddings" in cache:
                        group_embeddings = cache["group_embeddings"].astype(np.float32)
                    else:
                        group_embeddings = np.empty((0, embeddings.shape[-1]), dtype=np.float32)
                    if not class_groups:
                        class_groups = ["default"] * len(labels)
                    return labels, embeddings, class_groups, group_labels, group_embeddings

        labels: list[str] = []
        embeddings: list[np.ndarray] = []
        class_groups: list[str] = []
        group_labels: list[str] = []
        group_embeddings_list: list[np.ndarray] = []
        text_model = self._load_text_model()
        text_model.eval()

        with torch.no_grad():
            for definition in self.class_prompt_definitions:
                averaged = self._encode_prompt_set(text_model, definition.prompts)
                labels.append(definition.label)
                class_groups.append(definition.group)
                embeddings.append(averaged)

            for group_label, prompts in self.group_prompt_config.items():
                averaged = self._encode_prompt_set(text_model, prompts)
                group_labels.append(group_label)
                group_embeddings_list.append(averaged)

        text_embeddings = np.stack(embeddings, axis=0)
        if group_embeddings_list:
            group_embeddings = np.stack(group_embeddings_list, axis=0)
        else:
            group_embeddings = np.empty((0, text_embeddings.shape[-1]), dtype=np.float32)
        self.embedding_cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            self.embedding_cache_path,
            labels=np.array(labels),
            embeddings=text_embeddings,
            class_groups=np.array(class_groups),
            group_labels=np.array(group_labels),
            group_embeddings=group_embeddings,
            text_model_id=np.array([self.text_model_id]),
            prompt_hash=np.array([self.prompt_hash]),
        )
        return labels, text_embeddings, class_groups, group_labels, group_embeddings

    def _encode_prompt_set(self, text_model, prompts: list[str]) -> np.ndarray:
        expanded_prompts = self._expand_product_prompts(prompts)
        inputs = self.processor(
            text=expanded_prompts,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        text_output = text_model.get_text_features(**inputs)
        pooled = self._extract_pooled_output(text_output)
        pooled = pooled / pooled.norm(dim=-1, keepdim=True)
        averaged = pooled.mean(dim=0)
        averaged = averaged / averaged.norm()
        return averaged.cpu().numpy().astype(np.float32)

    def _expand_product_prompts(self, prompts: list[str]) -> list[str]:
        expanded: list[str] = []
        seen: set[str] = set()
        for prompt in prompts:
            base_prompt = " ".join(str(prompt).split())
            if not base_prompt:
                continue
            for context in PRODUCT_CONTEXT_VARIANTS:
                candidate = base_prompt if not context else f"{base_prompt}, {context}"
                if candidate not in seen:
                    seen.add(candidate)
                    expanded.append(candidate)
        if not expanded:
            raise ValueError("Each class or group must define at least one non-empty prompt.")
        return expanded

    def _extract_pooled_output(self, model_output: Any) -> torch.Tensor:
        if isinstance(model_output, torch.Tensor):
            return model_output
        if hasattr(model_output, "pooler_output"):
            return model_output.pooler_output
        if isinstance(model_output, (list, tuple)) and model_output:
            first_item = model_output[0]
            if isinstance(first_item, torch.Tensor):
                return first_item
        raise TypeError("Unable to extract text embedding tensor from model output.")

    def _build_group_to_class_indices(self) -> dict[str, list[int]]:
        group_to_class_indices: dict[str, list[int]] = {}
        for index, group in enumerate(self.class_groups):
            group_to_class_indices.setdefault(group, []).append(index)
        return group_to_class_indices

    def _crop_foreground(self, image: Image.Image) -> Image.Image:
        rgb_image = image.convert("RGB")
        pixel_array = np.array(rgb_image)
        mask = np.any(pixel_array < WHITE_THRESHOLD, axis=2)
        coords = np.argwhere(mask)
        if coords.size == 0:
            return rgb_image

        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        height, width = pixel_array.shape[:2]
        pad_y = max(8, int((y1 - y0) * FOREGROUND_PADDING_RATIO))
        pad_x = max(8, int((x1 - x0) * FOREGROUND_PADDING_RATIO))

        y0 = max(0, y0 - pad_y)
        x0 = max(0, x0 - pad_x)
        y1 = min(height, y1 + pad_y)
        x1 = min(width, x1 + pad_x)

        cropped = rgb_image.crop((x0, y0, x1, y1))
        side = max(cropped.width, cropped.height)
        square = Image.new("RGB", (side, side), (255, 255, 255))
        offset = ((side - cropped.width) // 2, (side - cropped.height) // 2)
        square.paste(cropped, offset)
        return square

    def _check_background_empty(self, image: Image.Image) -> bool:
        """Reject a nearly blank frame without rejecting thin, sparse jewellery."""
        arr = np.array(image.convert("RGB"))
        white_pixels = np.all(arr > WHITE_THRESHOLD - 10, axis=2).sum()
        return bool(
            white_pixels / max(1, arr.shape[0] * arr.shape[1])
            > EMPTY_BACKGROUND_RATIO
        )

    def _check_obvious_non_gold_color(self, image: Image.Image) -> tuple[bool, str]:
        """Reject a strongly green masked object before shape can dominate SigLIP.

        A rubber band and a ring/bangle have almost the same silhouette.  The
        production item crop has a pure-white background, so colour evidence
        from its foreground is a reliable high-precision guard for the green
        rubber-band failure without making broad assumptions about silver,
        white-gold, or stone-set jewellery.
        """
        pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
        foreground = np.any(pixels < WHITE_THRESHOLD, axis=2)
        foreground_pixels = pixels[foreground]
        count = int(foreground_pixels.shape[0])
        if count < MIN_COLOR_GATE_FOREGROUND_PIXELS:
            return False, "insufficient foreground for colour validation"

        red = foreground_pixels[:, 0]
        green = foreground_pixels[:, 1]
        blue = foreground_pixels[:, 2]
        chroma = foreground_pixels.max(axis=1) - foreground_pixels.min(axis=1)
        green_pixels = (
            (chroma >= 25)
            & (green >= red + 12)
            & (green >= blue + 8)
        )
        green_ratio = float(np.mean(green_pixels))
        rejected = green_ratio >= GREEN_DOMINANT_FOREGROUND_RATIO
        return (
            rejected,
            f"green-dominant non-gold colour (ratio={green_ratio:.3f}, pixels={count})",
        )

    def _check_negative_prompts(self, image_embedding: np.ndarray) -> float:
        """Check if the image matches negative prompts (non-jewelry items)."""
        return self._group_similarity(image_embedding, "negative")

    def _group_similarity(self, image_embedding: np.ndarray, group_label: str) -> float:
        group_index = self.group_index_by_label.get(group_label)
        if group_index is None or group_index >= len(self.group_embeddings):
            return 0.0
        similarity = image_embedding.flatten() @ self.group_embeddings[group_index].T
        return float(similarity)

    def _idol_orientation_views(self, cropped: Image.Image) -> Iterator[Image.Image]:
        """Align the silhouette's long axis vertically and try both ends up."""
        y, x = np.nonzero(np.any(np.asarray(cropped) < 230, axis=2))
        if len(x) < 15:
            return
        variance, axes = np.linalg.eigh(np.cov(np.stack((x, y))))
        if variance[1] < 1.26 * variance[0]:
            return
        angle = float(np.degrees(np.arctan2(axes[1, 1], axes[0, 1])) - 90)
        angle = (angle + 90) % 180 - 90
        for offset in ((angle, angle + 180) if abs(angle) > 7 else (angle + 180,)):
            rotated = cropped.rotate(offset, resample=Image.Resampling.BICUBIC,
                                     expand=True, fillcolor="white")
            yield self._crop_foreground(rotated)

    def _other_gold_similarities(
        self, image_embedding: np.ndarray, best_class_similarity: float,
    ) -> tuple[dict[str, float], float]:
        similarities = {
            group: float(image_embedding @ embedding)
            for group, embedding in self.other_gold_embeddings.items()
        }
        reference = max(
            best_class_similarity,
            max(self._group_similarity(image_embedding, group) for group in self.group_to_class_indices),
            max(similarities[group] for group in OTHER_GOLD_CONTROL_GROUPS),
        )
        return similarities, reference

    def _match_other_gold(
        self, image_embedding: np.ndarray, best_class_similarity: float, cropped: Image.Image,
    ) -> tuple[ScoreEntry, dict[str, str] | None] | None:
        if len(self.other_gold_embeddings) != len(OTHER_GOLD_PROMPT_GROUPS + OTHER_GOLD_CONTROL_GROUPS):
            return None
        similarities, reference = self._other_gold_similarities(image_embedding, best_class_similarity)
        candidate = max(OTHER_GOLD_PROMPT_GROUPS, key=similarities.__getitem__)
        similarity = similarities[candidate]
        margin = similarities[candidate] - reference
        if margin < OTHER_GOLD_MIN_MARGIN:
            original_idol_similarity = similarities[IDOL_PROMPT_GROUP]
            if (original_idol_similarity < ROTATED_IDOL_ENTRY_SIMILARITY
                    or original_idol_similarity < best_class_similarity - ROTATED_IDOL_MAX_CLASS_GAP):
                return None
            candidate = IDOL_PROMPT_GROUP
            margin = ROTATED_IDOL_MIN_MARGIN
            similarity = None
            for rotated in self._idol_orientation_views(cropped):
                embedding = self._embed_image(rotated)
                best_class = float((embedding @ self.text_embeddings.T).max())
                rotated_scores, rotated_reference = self._other_gold_similarities(embedding, best_class)
                idol_score = rotated_scores[IDOL_PROMPT_GROUP]
                rotated_reference = max(rotated_reference, rotated_scores["other_gold_nameplate_pendant"])
                if idol_score - rotated_reference >= margin:
                    margin = idol_score - rotated_reference
                    similarity = idol_score
            if similarity is None:
                return None
        confidence = float(torch.sigmoid(torch.tensor(margin * SIMILARITY_SCALE)))
        subclass = (
            {"id": GOD_IDOL_SUBCLASS, "display_name": "God Idol"}
            if candidate == IDOL_PROMPT_GROUP else None
        )
        return ScoreEntry(OTHER_GOLD_LABEL, similarity, confidence), subclass

    def _gold_verification_scores(
        self,
        image_embedding: np.ndarray,
    ) -> tuple[float, float, float]:
        return (
            self._group_similarity(image_embedding, "gold_verification"),
            self._group_similarity(image_embedding, "non_gold_metal"),
            self._check_negative_prompts(image_embedding),
        )

    def _has_strong_non_jewelry_evidence(
        self,
        image_embedding: np.ndarray,
    ) -> tuple[bool, str]:
        """Return only high-precision rejection evidence for foreign objects."""
        specific_foreign, specific_reason = self._has_specific_foreign_object_evidence(
            image_embedding
        )
        if specific_foreign:
            return True, specific_reason
        gold_sim, non_gold_sim, negative_sim = self._gold_verification_scores(
            image_embedding
        )
        rejection_sim = max(non_gold_sim, negative_sim)
        margin = rejection_sim - gold_sim
        rejected = (
            gold_sim < STRONG_NON_JEWELRY_MAX_GOLD_SIMILARITY
            and margin >= STRONG_NON_JEWELRY_MIN_MARGIN
        )
        reason = (
            f"strong non-jewellery evidence (g={gold_sim:.3f}, "
            f"ng={non_gold_sim:.3f}, neg={negative_sim:.3f}, "
            f"margin={margin:.3f})"
        )
        return rejected, reason

    def _verify_gold_embedding(
        self,
        original: Image.Image,
        image_embedding: np.ndarray,
    ) -> tuple[bool, float, str]:
        if self._check_background_empty(original):
            return False, 0.0, "empty background"

        gold_sim, non_gold_sim, negative_sim = self._gold_verification_scores(
            image_embedding
        )
        rejection_sim = max(non_gold_sim, negative_sim)

        if gold_sim >= rejection_sim and gold_sim > 0.05:
            return (
                True,
                float(gold_sim),
                f"gold (g={gold_sim:.3f} >= reject={rejection_sim:.3f})",
            )
        if gold_sim > 0.12:
            return True, float(gold_sim), f"gold (g={gold_sim:.3f} > 0.12)"
        return (
            False,
            float(rejection_sim),
            (
                "not gold "
                f"(g={gold_sim:.3f}, ng={non_gold_sim:.3f}, neg={negative_sim:.3f})"
            ),
        )

    def verify_gold_jewelry(self, image: Image.Image) -> tuple[bool, float, str]:
        """Check whether an image has stronger gold than rejection evidence."""
        original = image.convert("RGB")
        cropped = self._crop_foreground(original)

        merged = _normalize_vector(
            np.expand_dims((self._embed_image(original) + self._embed_image(cropped)) / 2.0, axis=0)
        )[0]
        return self._verify_gold_embedding(original, merged)

    def _embed_image(self, image: Image.Image) -> np.ndarray:
        model_inputs = self.processor(images=image, return_tensors="np")
        output_tensors = self.session.run(
            None,
            {self.session.get_inputs()[0].name: model_inputs["pixel_values"].astype(np.float32)},
        )
        embedding = output_tensors[self.embedding_output_index].astype(np.float32)
        return _normalize_vector(embedding)[0]

    def classify_image(
        self,
        image: Image.Image,
        image_path: str | None = None,
    ) -> PredictionResult:
        original = image.convert("RGB")
        cropped = self._crop_foreground(original)

        original_embedding = self._embed_image(original)
        cropped_embedding = self._embed_image(cropped)
        merged_embedding = _normalize_vector(
            np.expand_dims((original_embedding + cropped_embedding) / 2.0, axis=0)
        )[0]

        similarities = merged_embedding @ self.text_embeddings.T
        probabilities = self._compute_class_probabilities(
            similarities,
            merged_embedding,
        )
        scores = [
            ScoreEntry(
                label=label,
                similarity=float(similarities[index]),
                confidence=float(probabilities[index]),
            )
            for index, label in enumerate(self.labels)
        ]
        scores.sort(key=lambda item: item.confidence, reverse=True)
        model_score = scores[0]
        jewellery_subclass = None

        # 1. Always produce the standalone SigLIP category prediction first.
        # The broad gold/non-gold prompts are diagnostic only: saved history
        # shows they reject real thin jewellery too often to be a category gate.
        is_gold, gold_conf, gold_reason = self._verify_gold_embedding(
            original,
            merged_embedding,
        )
        obvious_non_gold_color, color_reason = self._check_obvious_non_gold_color(
            original
        )
        strong_non_jewelry, rejection_reason = self._has_strong_non_jewelry_evidence(
            merged_embedding
        )
        if self._check_background_empty(original):
            base_label = NOT_GOLD_LABEL
            base_confidence = float(gold_conf)
            decision_source = "empty_background"
        elif obvious_non_gold_color:
            base_label = NOT_GOLD_LABEL
            base_confidence = float(max(gold_conf, model_score.confidence))
            decision_source = "obvious_non_gold_color"
            gold_reason = color_reason
        elif strong_non_jewelry:
            base_label = NOT_GOLD_LABEL
            base_confidence = float(max(gold_conf, model_score.confidence))
            decision_source = "strong_non_jewelry"
            gold_reason = rejection_reason
        else:
            other_gold = self._match_other_gold(merged_embedding, float(similarities.max()), cropped)
            if other_gold is not None:
                model_score, jewellery_subclass = other_gold
                for score in scores:
                    score.confidence *= 1.0 - model_score.confidence
                scores.insert(0, model_score)
            base_label = model_score.label
            base_confidence = model_score.confidence
            decision_source = "siglip"
            if not is_gold:
                gold_reason = f"advisory only; SigLIP category retained; {gold_reason}"

        # 3. Apply learned examples after the standalone model decision. This
        # keeps learning useful for known mistakes without hiding model output.
        if decision_source in {
            "empty_background",
            "obvious_non_gold_color",
            "strong_non_jewelry",
        }:
            gallery_result = GallerySearchResult(None, 0.0)
        else:
            gallery_result = self.gallery.search(
                merged_embedding,
                expected_label=base_label,
            )
        gallery_label = gallery_result.label
        gallery_sim = gallery_result.similarity
        gallery_match = gallery_label is not None
        final_label = gallery_label if gallery_match else base_label
        final_confidence = (
            max(base_confidence, min(0.98, gallery_sim))
            if gallery_match
            else base_confidence
        )
        if gallery_match:
            gallery_action = (
                "confirmation" if gallery_label == base_label else "correction"
            )
            decision_source = f"gallery_{gallery_action}"
            gold_reason = (
                f"learned {gallery_action}: {gallery_label} (sim={gallery_sim:.3f}); "
                f"base={base_label}; {gold_reason}"
            )

        return PredictionResult(
            label=final_label,
            confidence=final_confidence,
            scores=scores,
            image_path=image_path,
            original_image=original,
            cropped_image=cropped,
            gallery_match=gallery_match,
            gallery_similarity=gallery_sim,
            gallery_support=gallery_result.support,
            gallery_margin=gallery_result.margin,
            is_gold_jewelry=final_label != NOT_GOLD_LABEL,
            gold_verification_reason=gold_reason,
            model_label=model_score.label,
            model_confidence=model_score.confidence,
            decision_source=decision_source,
            jewellery_subclass=jewellery_subclass if final_label == OTHER_GOLD_LABEL else None,
        )

    def _compute_class_probabilities(
        self,
        class_similarities: np.ndarray,
        image_embedding: np.ndarray,
    ) -> np.ndarray:
        if not self.group_labels:
            scaled = class_similarities * SIMILARITY_SCALE
            return torch.softmax(torch.from_numpy(scaled), dim=-1).numpy()

        group_similarities = image_embedding @ self.group_embeddings.T
        group_scaled = group_similarities * SIMILARITY_SCALE
        group_probabilities = torch.softmax(torch.from_numpy(group_scaled), dim=-1).numpy()

        class_probabilities = np.zeros_like(class_similarities, dtype=np.float32)
        for group_label, class_indices in self.group_to_class_indices.items():
            group_index = self.group_index_by_label.get(group_label)
            if group_index is None:
                continue
            group_probability = float(group_probabilities[group_index])
            group_scores = class_similarities[class_indices] * SIMILARITY_SCALE
            within_group = torch.softmax(torch.from_numpy(group_scores), dim=-1).numpy()
            for class_index, class_probability in zip(class_indices, within_group, strict=False):
                # A group with two categories must not give each category an
                # automatic 1/2 disadvantage against a one-category group.
                # Balance group mass by its class count, then normalize below.
                class_probabilities[class_index] = (
                    group_probability
                    * len(class_indices)
                    * float(class_probability)
                )

        total = float(class_probabilities.sum())
        if total <= 0:
            scaled = class_similarities * SIMILARITY_SCALE
            return torch.softmax(torch.from_numpy(scaled), dim=-1).numpy()
        return class_probabilities / total

    def classify_path(self, image_path: str | Path) -> PredictionResult:
        path = Path(image_path)
        image = Image.open(path).convert("RGB")
        return self.classify_image(image, image_path=str(path))


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Zero-shot jewelry classifier using SigLIP2 ONNX image encoder.",
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to the input image.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_ONNX_MODEL,
        help="Path to the ONNX vision encoder model.",
    )
    parser.add_argument(
        "--prompts",
        default=DEFAULT_PROMPT_FILE,
        help="Path to the prompt JSON file.",
    )
    parser.add_argument(
        "--text-model",
        default=DEFAULT_TEXT_MODEL_ID,
        help="Hugging Face text model id used to build label embeddings.",
    )
    parser.add_argument(
        "--cache",
        default=DEFAULT_CACHE_FILE,
        help="Path to the cached text embeddings file.",
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()
    classifier = JewelryZeroShotClassifier(
        onnx_model_path=args.model,
        prompt_path=args.prompts,
        text_model_id=args.text_model,
        embedding_cache_path=args.cache,
    )
    prediction = classifier.classify_path(args.image)

    print(f"Image: {prediction.image_path}")
    print(f"Predicted class: {prediction.label}")
    print(f"Confidence: {prediction.confidence:.2%}")
    print("Scores:")
    for score in prediction.scores:
        print(
            f"  - {score.label:<14} confidence={score.confidence:.2%} "
            f"similarity={score.similarity:.4f}"
        )


if __name__ == "__main__":
    main()
