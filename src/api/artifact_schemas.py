"""
Schemas for completion artifacts exposed via custom API routes.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ArtifactObject(BaseModel):
    """A downloadable artifact generated from a completion."""

    key: str
    kind: str
    filename: str
    mime_type: str
    size_bytes: int = 0
    download_path: str


class ArtifactManifestResponse(BaseModel):
    """Public manifest for completion artifacts."""

    completion_id: str
    model: str
    created_at: int
    artifacts: list[ArtifactObject] = Field(default_factory=list)
