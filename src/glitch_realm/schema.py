from pydantic import Field
from scope.core.pipelines.base_schema import (
    BasePipelineConfig,
    ModeDefaults,
    UsageType,
    ui_field_config,
)


class GlitchRealmConfig(BasePipelineConfig):
    """Main pipeline configuration for Glitch Realm VJ effect."""

    pipeline_id = "glitch-realm"
    pipeline_name = "Glitch Realm"
    pipeline_description = "Digital glitch VJ effect with pixel shift, RGB split, scanlines, and shockwaves"
    supports_prompts = False
    modes = {"video": ModeDefaults(default=True)}

    pixel_shift: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Horizontal pixel shift amount (0=off, 1=max displacement)",
        json_schema_extra=ui_field_config(
            order=1, label="Pixel Shift", category="effect"
        ),
    )

    color_distort: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description="RGB channel separation amount (0=aligned, 1=full split)",
        json_schema_extra=ui_field_config(
            order=2, label="Color Distort", category="effect"
        ),
    )

    scanlines: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="CRT scanline intensity (0=off, 1=heavy lines)",
        json_schema_extra=ui_field_config(
            order=3, label="Scanlines", category="effect"
        ),
    )

    noise_level: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Static noise overlay level",
        json_schema_extra=ui_field_config(
            order=4, label="Noise Level", category="effect"
        ),
    )

    shockwave: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Radial shockwave pulse intensity",
        json_schema_extra=ui_field_config(
            order=5, label="Shockwave", category="effect"
        ),
    )


class GlitchRealmPreConfig(GlitchRealmConfig):
    """Preprocessor variant."""

    pipeline_id = "glitch-realm-pre"
    pipeline_name = "Glitch Realm (Pre)"
    pipeline_description = "Preprocess video with glitch realm effect"
    usage = [UsageType.PREPROCESSOR]


class GlitchRealmPostConfig(GlitchRealmConfig):
    """Post-processor variant."""

    pipeline_id = "glitch-realm-post"
    pipeline_name = "Glitch Realm (Post)"
    pipeline_description = "Post-process video with glitch realm effect"
    usage = [UsageType.POSTPROCESSOR]
