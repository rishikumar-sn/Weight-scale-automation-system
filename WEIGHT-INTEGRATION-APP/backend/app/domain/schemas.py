from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class NormalizedRoi(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    width: float = Field(gt=0.0, le=1.0)
    height: float = Field(gt=0.0, le=1.0)


class RoiSettings(BaseModel):
    processing: NormalizedRoi | None = None
    testbed_guide: NormalizedRoi | None = None
    apriltag: NormalizedRoi | None = None


class ItemClassificationConfirmation(BaseModel):
    index: int = Field(ge=1)
    label: str = Field(min_length=1, max_length=120)
    learn: bool = False


class ClassificationConfirmation(BaseModel):
    label: str | None = Field(default=None, min_length=1, max_length=120)
    learn: bool = False
    override_not_gold: bool = False
    items: list[ItemClassificationConfirmation] | None = None
    piece_count: int | None = Field(default=None, strict=True, ge=1, le=999)


class OpenSessionRequest(BaseModel):
    session_id: str = Field(max_length=100)
    declared_piece_count: int | None = Field(default=None, strict=True, ge=1, le=999)

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str) -> str:
        value = value.strip()
        if not value or not value.isprintable():
            raise ValueError("Enter a valid Session ID.")
        return value


class TareCaptureRequest(BaseModel):
    mode: Literal["pledge", "release"]
    session_ref: int = Field(gt=0)
    job_id: str | None = None


class JobState(BaseModel):
    status: Literal["idle", "queued", "running", "complete", "failed"] = "idle"
    stage: str = ""
    message: str = ""
    percent: int = Field(default=0, ge=0, le=100)
    seconds_remaining: int = Field(default=0, ge=0)
    error: str | None = None


class CaptureSummary(BaseModel):
    id: str
    captured_at: str
    weight_g: float | None
    classification: dict[str, Any] = {}
    result: dict[str, Any] = {}
    job: JobState = JobState()


class CameraFlickerSettings(BaseModel):
    mode: Literal["driver", "temporal_average", "adaptive", "normal", "driver_50", "driver_60", "shutter_100", "shutter_50", "average_30", "average_90", "row", "hybrid", "adaptive_average"]


class CameraRotationSettings(BaseModel):
    rotation: Literal[90, -90]


class ScaleSettings(BaseModel):
    model: Literal["embsys_wm", "essae_jx500", "accet_cg1003l"]


class PacketScannerSettings(BaseModel):
    model: Literal["embsys", "iifl", "manapuram", "fedbank"]


class StoneAnalysisSettings(BaseModel):
    enable_weight_estimation: bool


class CaptureSettings(BaseModel):
    record_video: bool


class ModelSettings(BaseModel):
    model_config = {"extra": "forbid"}

    foreign_objects: bool = True
    component_presence: bool = True
    rim_filter: bool = True
    thread_only: bool = True
    real_print: bool = True
    semantic_validation: bool = True
    bangle_placement: bool = True
    thread_segmentation: bool = True
