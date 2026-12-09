"""Offline Patch32 vision and cached text embeddings for the Lite installer."""
from pathlib import Path

from transformers import SiglipImageProcessor

from Classification.jewelry_classifier import JewelryZeroShotClassifier


ASSET_DIR = Path(__file__).resolve().parent / "siglip2-base-patch32-256"


class Patch32Classifier(JewelryZeroShotClassifier):
    def _load_processor(self):
        return SiglipImageProcessor.from_pretrained(ASSET_DIR, local_files_only=True)

    def _load_text_model(self):
        raise RuntimeError("Patch32 prompt embeddings are missing or stale; restore the Lite caches.")
