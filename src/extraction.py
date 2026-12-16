"""
Interactive entity extraction over HTTP.

Only runs the shape-driven extraction: no triplestore reads or writes. The text is segmented with a configured
target (see segmentation.targets in the app config), and each entity found is returned with its UTF-16 code unit
offsets in the submitted text, matching the offsets used by JavaScript strings.
"""
import re
from typing import Optional

from fastapi import HTTPException
from pydantic import BaseModel, Field

from .config import get_config
from .task.entity_extraction import create_segmentor


class ExtractionRequest(BaseModel):
    text: str = Field(
        description="Text to extract entities from; offsets in the response are UTF-16 code unit offsets into this text"
    )
    target: Optional[str] = Field(
        default=None,
        description="Name of a configured target (segmentation.targets); defaults to the first target"
    )


class ExtractedEntity(BaseModel):
    start: int
    end: int
    type: str
    typeLabel: str
    entityText: str


def _local_name(uri: str) -> str:
    """The last segment of a URI, used as a fallback label for a type without a shape name."""
    return re.split(r"[#/]", uri.rstrip("#/"))[-1] or uri


def _utf16_offset(text: str, offset: int) -> int:
    """
    Convert a Python string offset (Unicode code points) to a UTF-16 code unit offset, as used by JavaScript
    strings and ProseMirror positions. Characters outside the Basic Multilingual Plane (e.g. emoji) are one code
    point in Python but two UTF-16 code units.
    """
    if offset <= 0:
        return 0
    return len(text[:offset].encode("utf-16-le")) // 2


def extract_entities(text: str, target: Optional[str] = None) -> list[ExtractedEntity]:
    """
    Extract the entities of the text along the target's SHACL shapes. Returns each entity with its UTF-16 code unit
    offsets in the text, its RDF type (the shape's sh:targetClass, or the relation's sh:class for a placeholder), a
    human-readable label for that type (the shape's name, or the local name of the type URI) and the text it was
    found in. Writes nothing to the triplestore and does not look up related entities there.
    """
    targets = get_config().segmentation.targets
    if target is None:
        target = next(iter(targets))
    elif target not in targets:
        raise HTTPException(status_code=404, detail=f"Unknown target {target!r}")

    if not text.strip():
        return []

    segmentor = create_segmentor(target)
    # No task (so no AI call is recorded) and no target resource (so no related entities are fetched)
    result = segmentor.segment_and_validate(text)
    entities = []
    for segment in result["segments"]:
        entity_type = segment.get("class") or segmentor.target_classes.get(segment.get("shape"))
        if not entity_type:
            continue
        entities.append(ExtractedEntity(
            start=_utf16_offset(text, segment["start"]),
            end=_utf16_offset(text, segment["end"]),
            type=entity_type,
            typeLabel=getattr(segmentor, "class_names", {}).get(entity_type) or _local_name(entity_type),
            entityText=segment["text"],
        ))
    return entities
