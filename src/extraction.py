"""
Interactive entity extraction over HTTP.

Only runs the shape-driven extraction: no triplestore writes. The text is segmented with a configured target (see
segmentation.targets in the app config), and each entity found is returned with its UTF-16 code unit offsets in the
submitted text, matching the offsets used by JavaScript strings. The request can override the target's shape with
SHACL Turtle, select node shapes, and list existing related entities by URI so the extracted entities can refer to
them. Relations between extracted entities and to those related entities are returned with each entity.
"""
import json
import os
import re
from collections import OrderedDict
from threading import Lock
from typing import Optional

from fastapi import HTTPException
from pydantic import BaseModel, Field

from .config import get_config
from .task.entity_extraction import create_segmentor

# Interactive extraction responses of exactly the same request are cached, so they do not call the LLM again
EXTRACTION_CACHE_SIZE = max(0, int(os.environ.get("EXTRACTION_CACHE_SIZE", "20")))
_extraction_cache: OrderedDict[tuple, "ExtractionResponse"] = OrderedDict()
_extraction_cache_lock = Lock()


def _cache_key(
    text: str,
    target: str,
    shape: Optional[str],
    node_shapes: Optional[list[str]],
    related_entity_uris: Optional[list[str]],
    context: Optional[list["ExtractionContext"]],
) -> tuple:
    return (
        text,
        target,
        shape,
        tuple(node_shapes) if node_shapes is not None else None,
        tuple(related_entity_uris) if related_entity_uris is not None else None,
        tuple(json.dumps(entry.model_dump(), sort_keys=True) for entry in context)
        if context is not None else None,
    )


def _cache_get(key: tuple) -> Optional["ExtractionResponse"]:
    with _extraction_cache_lock:
        if key not in _extraction_cache:
            return None
        _extraction_cache.move_to_end(key)
        return _extraction_cache[key]


def _cache_put(key: tuple, value: "ExtractionResponse") -> None:
    with _extraction_cache_lock:
        _extraction_cache[key] = value
        _extraction_cache.move_to_end(key)
        while len(_extraction_cache) > EXTRACTION_CACHE_SIZE:
            _extraction_cache.popitem(last=False)


class ExtractionContext(BaseModel):
    uri: str = Field(
        description="URI of an existing context entity outside the text, e.g. the behandeling"
    )
    shape: Optional[str] = Field(
        default=None,
        description="URI of the node shape of the context entity in the shape graph, or SHACL Turtle"
    )
    shapeTurtle: Optional[str] = Field(
        default=None,
        description="SHACL Turtle defining the context entity's node shape when it is not in the shape graph"
    )
    label: Optional[str] = Field(
        default=None,
        description="Optional label describing the context entity to the LLM"
    )
    type: Optional[str] = Field(
        default=None,
        description="Optional RDF type of the context entity when no shape is given"
    )


class ExtractionRequest(BaseModel):
    text: str = Field(
        description="Text to extract entities from; offsets in the response are UTF-16 code unit offsets into this text"
    )
    target: Optional[str] = Field(
        default=None,
        description="Name of a configured target (segmentation.targets); defaults to the first target"
    )
    shape: Optional[str] = Field(
        default=None,
        description="SHACL shape (Turtle) to use instead of the target's shape file; defaults to the target's shape"
    )
    nodeShapes: Optional[list[str]] = Field(
        default=None,
        description="Node shape URIs to select from the shape; defaults to the target's node shapes, or all node "
                    "shapes in the shape when a custom shape is given"
    )
    relatedEntities: Optional[list[str]] = Field(
        default=None,
        description="URIs of existing entities related to the text, which new entities can refer to; fetched from the "
                    "triplestore for their types and labels"
    )
    context: Optional[list[ExtractionContext]] = Field(
        default=None,
        description="Existing context entities outside the text (e.g. the behandeling and besluit) with their node "
                    "shape; discovered entities can be related to them and relations from them are returned in the "
                    "proposed turtle"
    )


class ExtractedRelationTarget(BaseModel):
    entityId: Optional[str] = Field(
        default=None,
        description="Id of another extracted entity, when the relation refers to one"
    )
    uri: Optional[str] = Field(
        default=None,
        description="URI of an existing related entity, when the relation refers to one"
    )
    start: Optional[int] = Field(
        default=None,
        description="UTF-16 start offset of the mention of an existing related entity, when known"
    )
    end: Optional[int] = Field(
        default=None,
        description="UTF-16 end offset of the mention of an existing related entity, when known"
    )
    entityText: Optional[str] = Field(
        default=None,
        description="Text of the mention of an existing related entity, when known"
    )


class ExtractedRelation(BaseModel):
    predicate: str
    object: ExtractedRelationTarget


class ExtractedEntity(BaseModel):
    id: str
    uri: str
    start: int
    end: int
    type: str
    typeLabel: str
    entityText: str
    relations: list[ExtractedRelation] = Field(default_factory=list)


class ExtractionResponse(BaseModel):
    entities: list[ExtractedEntity] = Field(default_factory=list)
    turtle: str = Field(
        default="",
        description="Turtle of the proposed new entities and context relations; not yet written to the triplestore"
    )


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


def _relations(
    text: str,
    segment: dict,
    entity_ids: dict[str, str],
) -> list[ExtractedRelation]:
    relations = []
    for prop in segment.get("properties", []):
        if "ref" not in prop or not prop.get("path"):
            continue
        ref = prop["ref"]
        if ref in entity_ids:
            target = ExtractedRelationTarget(entityId=entity_ids[ref])
        elif "start" in prop and "end" in prop:
            target = ExtractedRelationTarget(
                uri=ref,
                start=_utf16_offset(text, prop["start"]),
                end=_utf16_offset(text, prop["end"]),
                entityText=prop.get("text"),
            )
        else:
            target = ExtractedRelationTarget(uri=ref)
        relations.append(ExtractedRelation(predicate=prop["path"], object=target))
    return relations


def _resolve_target(target: Optional[str]) -> str:
    targets = get_config().segmentation.targets
    if target is None:
        return next(iter(targets))
    if target not in targets:
        raise HTTPException(status_code=404, detail=f"Unknown target {target!r}")
    return target


def _create_segmentor(
    target: str,
    shape: Optional[str],
    node_shapes: Optional[list[str]],
    related_entity_uris: Optional[list[str]],
    context: Optional[list[ExtractionContext]],
):
    if shape is not None and node_shapes is None:
        # A custom shape without a selection: use all node shapes in it
        node_shapes = []
    options = {
        "shape": shape,
        "node_shapes": node_shapes,
        "related_entity_uris": related_entity_uris,
        "context": context,
    }
    options = {key: value for key, value in options.items() if value is not None}
    try:
        return create_segmentor(target, **options)
    except Exception as error:
        raise HTTPException(status_code=400, detail=f"Could not load extraction shape: {error}") from error


def _build_response(text: str, segmentor, result: dict) -> ExtractionResponse:
    segments = result["segments"]
    entity_ids = {
        segment["uri"]: segment.get("key") or f"N{index + 1}"
        for index, segment in enumerate(segments)
    }

    entities = []
    for segment in segments:
        entity_type = segment.get("class") or segmentor.target_classes.get(segment.get("shape"))
        if not entity_type:
            continue
        entities.append(ExtractedEntity(
            id=entity_ids[segment["uri"]],
            uri=segment["uri"],
            start=_utf16_offset(text, segment["start"]),
            end=_utf16_offset(text, segment["end"]),
            type=entity_type,
            typeLabel=segmentor.class_names.get(entity_type) or _local_name(entity_type),
            entityText=segment["text"],
            relations=_relations(text, segment, entity_ids),
        ))
    return ExtractionResponse(entities=entities, turtle=result.get("turtle", ""))


def extract_entities(
    text: str,
    target: Optional[str] = None,
    shape: Optional[str] = None,
    node_shapes: Optional[list[str]] = None,
    related_entity_uris: Optional[list[str]] = None,
    context: Optional[list[ExtractionContext]] = None,
) -> ExtractionResponse:
    """
    Extract the entities of the text along the target's SHACL shapes, or a custom shape. Returns each entity with its
    URI and UTF-16 code unit offsets in the text, its RDF type (the shape's sh:targetClass, or the relation's sh:class
    for a placeholder), a human-readable label for that type (the shape's name, or the local name of the type URI),
    the text it was found in, and its relations to other extracted entities, existing related entities or context
    entities, together with the Turtle of the proposed additions (new entities and relations from context entities).
    Writes nothing to the triplestore; related and context entities are only read to determine their types and labels.
    """
    target = _resolve_target(target)
    if not text.strip():
        return ExtractionResponse()

    cache_key = _cache_key(text, target, shape, node_shapes, related_entity_uris, context)
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    segmentor = _create_segmentor(target, shape, node_shapes, related_entity_uris, context)
    # No task (so no AI call is recorded) and no target resource (so no related entities are fetched by query)
    result = segmentor.segment_and_validate(text)
    response = _build_response(text, segmentor, result)
    _cache_put(cache_key, response)
    return response
