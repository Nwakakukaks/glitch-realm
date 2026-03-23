"""
glitch_realm: Digital glitch/abstract VJ effect plugin for Scope.
"""

from scope.core.plugins.hookspecs import hookimpl


@hookimpl
def register_pipelines(register):
    from .pipeline import (
        GlitchRealmPipeline,
        GlitchRealmPrePipeline,
        GlitchRealmPostPipeline,
    )

    register(GlitchRealmPipeline)
    register(GlitchRealmPrePipeline)
    register(GlitchRealmPostPipeline)
