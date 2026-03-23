from typing import TYPE_CHECKING

import torch
from scope.core.pipelines.interface import Pipeline, Requirements

from .effects.glitch import glitch_realm_effect
from .schema import GlitchRealmConfig, GlitchRealmPreConfig, GlitchRealmPostConfig

if TYPE_CHECKING:
    from scope.core.pipelines.base_schema import BasePipelineConfig


class _BaseGlitchRealmPipeline(Pipeline):
    CONFIG_CLASS: type["BasePipelineConfig"] = GlitchRealmConfig

    @classmethod
    def get_config_class(cls) -> type["BasePipelineConfig"]:
        return cls.CONFIG_CLASS

    def __init__(self, device: torch.device | None = None, **kwargs):
        self.device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._time = 0.0

    def prepare(self, **kwargs) -> Requirements:
        return Requirements(input_size=1)

    def __call__(self, **kwargs) -> dict:
        video = kwargs.get("video")
        if video is None:
            raise ValueError("glitch-realm pipelines require video input")

        frames = torch.stack([frame.squeeze(0) for frame in video], dim=0)
        frames = frames.to(device=self.device, dtype=torch.float32) / 255.0

        self._time += 0.016

        out = glitch_realm_effect(
            frames=frames,
            pixel_shift=kwargs.get("pixel_shift", 0.5),
            color_distort=kwargs.get("color_distort", 0.4),
            scanlines=kwargs.get("scanlines", 0.6),
            noise_level=kwargs.get("noise_level", 0.3),
            shockwave=kwargs.get("shockwave", 0.5),
            time=self._time,
        )
        return {"video": out.clamp(0, 1)}


class GlitchRealmPipeline(_BaseGlitchRealmPipeline):
    CONFIG_CLASS = GlitchRealmConfig


class GlitchRealmPrePipeline(_BaseGlitchRealmPipeline):
    CONFIG_CLASS = GlitchRealmPreConfig


class GlitchRealmPostPipeline(_BaseGlitchRealmPipeline):
    CONFIG_CLASS = GlitchRealmPostConfig
