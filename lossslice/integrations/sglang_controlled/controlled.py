"""Isolated SGLang model registration, loaded only in the controlled actor process."""

from safetensors.torch import load_file
from sglang.srt.models.gemma4_mm import Gemma4ForConditionalGeneration as Native

from ..writeback_serving import restore_sidecar, settings


class Gemma4ForConditionalGeneration(Native):
    def load_weights(self, weights):
        path, proof = settings()
        result = super().load_weights(weights)
        layers = self.language_model.layers
        if len(layers) != 42:
            raise ValueError("Gemma-4-E4B-it required")
        state = load_file(str(path))
        restore_sidecar(layers, state, proof["alpha"])
        return result


EntryClass = Gemma4ForConditionalGeneration
