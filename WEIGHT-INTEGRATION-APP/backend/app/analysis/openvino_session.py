"""CPU inference for the quantized Lite models."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import openvino as ov
import yaml


@lru_cache(maxsize=1)
def _core() -> ov.Core:
    return ov.Core()


class OpenVinoSession:
    def __init__(self, model_path: Path):
        metadata = yaml.safe_load(model_path.with_suffix(".yaml").read_text(encoding="utf-8"))
        self.metadata = {key: str(value) for key, value in metadata.items()}
        self.compiled = _core().compile_model(
            str(model_path), "CPU",
            {"PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 1, "INFERENCE_NUM_THREADS": 4},
        )
        self.input = SimpleNamespace(
            name=self.compiled.input(0).get_any_name(),
            shape=list(self.compiled.input(0).shape),
        )

    def get_inputs(self):
        return [self.input]

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map=self.metadata)

    def run(self, output_names, inputs):
        if output_names is not None:
            raise ValueError("Lite models return all outputs in graph order")
        result = self.compiled.create_infer_request().infer(inputs)
        return [result[port] for port in self.compiled.outputs]
