"""Reality-grounding primitives for Cogitron.

This package stores sourced claims and surfaces possible contradictions. It
does not decide which source is true; resolution requires evidence review.
"""

from cogitron.reality.foundation import RealityClaim, RealityConflict, RealityStore

__all__ = ["RealityClaim", "RealityConflict", "RealityStore"]
