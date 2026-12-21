import pytest
from fastapi import HTTPException

import src.extraction as extraction


@pytest.fixture(autouse=True)
def clear_extraction_cache():
    extraction._extraction_cache.clear()
    yield
    extraction._extraction_cache.clear()


class FakeSegmentor:
    target_classes = {
        "http://example.org/shape/BesluitShape": "http://example.org/ns#Besluit",
        "http://example.org/shape/ArtikelShape": "http://example.org/ns#Artikel",
    }
    class_names = {
        "http://example.org/ns#Besluit": "Besluitvorming",
    }

    def __init__(self, text):
        self.text = text
        self.calls = []

    TURTLE = "<http://example.org/id/besluit/1> a <http://example.org/ns#Besluit> .\n"

    def segment_and_validate(self, text, task=None, target=None):
        self.calls.append({"text": text, "task": task, "target": target})
        return {"turtle": self.TURTLE, "segments": [
            {"key": "N1", "uri": "http://example.org/id/besluit/1",
             "shape": "http://example.org/shape/BesluitShape",
             "text": "1. Een besluit.", "start": 0, "end": 15, "properties": [
                 {"path": "http://example.org/ns#inhoud", "text": "Een besluit.",
                  "start": 3, "end": 14},
                 {"path": "http://example.org/ns#heeftDeel",
                  "ref": "http://example.org/id/artikel/1"},
                 {"path": "http://example.org/ns#heeftNotulen",
                  "ref": "http://example.org/id/document/1"},
                 {"path": "http://example.org/ns#isGehoudenDoor",
                  "ref": "http://example.org/id/org/1", "text": "de Gemeenteraad",
                  "start": 50, "end": 65},
             ]},
            {"key": "N2", "uri": "http://example.org/id/artikel/1",
             "shape": "http://example.org/shape/ArtikelShape",
             "text": "Artikel 1. Een artikel.", "start": 17, "end": 41, "properties": []},
            # A placeholder has no shape, only the class of the relation it fills
            {"key": "P1", "uri": "http://example.org/id/document/1",
             "shape": None, "class": "http://xmlns.com/foaf/0.1/Document",
             "text": "de notulen", "start": 50, "end": 60, "properties": []},
        ]}


def test_extract_entities_returns_offsets_type_text_id_and_relations(monkeypatch):
    created = []

    def create_segmentor(target, **options):
        segmentor = FakeSegmentor("")
        created.append((target, options, segmentor))
        return segmentor

    monkeypatch.setattr(extraction, "create_segmentor", create_segmentor)
    text = "1. Een besluit.\n\nArtikel 1. Een artikel."

    response = extraction.extract_entities(text)
    entities = response.entities

    # The first configured target is the default; no task and no target resource are passed, so nothing is written
    target, options, segmentor = created[0]
    assert target == next(iter(extraction.get_config().segmentation.targets))
    assert options == {}
    assert segmentor.calls == [{"text": text, "task": None, "target": None}]
    assert response.turtle == FakeSegmentor.TURTLE
    assert [entity.model_dump() for entity in entities] == [
        {"id": "N1", "uri": "http://example.org/id/besluit/1", "start": 0, "end": 15,
         "type": "http://example.org/ns#Besluit", "typeLabel": "Besluitvorming",
         "entityText": "1. Een besluit.", "relations": [
             {"predicate": "http://example.org/ns#heeftDeel",
              "object": {"entityId": "N2", "uri": None, "start": None, "end": None,
                         "entityText": None}},
             {"predicate": "http://example.org/ns#heeftNotulen",
              "object": {"entityId": "P1", "uri": None, "start": None, "end": None,
                         "entityText": None}},
             {"predicate": "http://example.org/ns#isGehoudenDoor",
              "object": {"entityId": None, "uri": "http://example.org/id/org/1",
                         "start": 50, "end": 65, "entityText": "de Gemeenteraad"}},
         ]},
        {"id": "N2", "uri": "http://example.org/id/artikel/1", "start": 17, "end": 41,
         "type": "http://example.org/ns#Artikel", "typeLabel": "Artikel",
         "entityText": "Artikel 1. Een artikel.", "relations": []},
        {"id": "P1", "uri": "http://example.org/id/document/1", "start": 50, "end": 60,
         "type": "http://xmlns.com/foaf/0.1/Document", "typeLabel": "Document",
         "entityText": "de notulen", "relations": []},
    ]


def test_extract_entities_returns_utf16_offsets(monkeypatch):
    class EmojiSegmentor(FakeSegmentor):
        def segment_and_validate(self, text, task=None, target=None):
            start = text.index("besluit")
            mention = text.index("Gemeenteraad")
            return {"segments": [
                {"key": "N1", "uri": "http://example.org/id/besluit/1",
                 "shape": "http://example.org/shape/BesluitShape",
                 "text": "besluit", "start": start, "end": start + len("besluit"),
                 "properties": [
                     {"path": "http://example.org/ns#isGehoudenDoor",
                      "ref": "http://example.org/id/org/1",
                      "text": "Gemeenteraad", "start": mention,
                      "end": mention + len("Gemeenteraad")},
                 ]},
            ]}

    monkeypatch.setattr(extraction, "create_segmentor",
                        lambda target, **options: EmojiSegmentor(""))
    text = "😀 besluit van de Gemeenteraad"

    entities = extraction.extract_entities(text).entities

    # The emoji is one code point in Python but two UTF-16 code units in JavaScript
    assert entities[0].start == 3
    assert entities[0].end == 10
    assert text.encode("utf-16-le")[3 * 2:10 * 2].decode("utf-16-le") == "besluit"
    mention = entities[0].relations[0].object
    assert mention.uri == "http://example.org/id/org/1"
    assert mention.entityText == "Gemeenteraad"
    assert text.encode("utf-16-le")[mention.start * 2:mention.end * 2].decode("utf-16-le") == \
        "Gemeenteraad"


def test_extract_entities_accepts_a_configured_target(monkeypatch):
    monkeypatch.setattr(extraction, "create_segmentor",
                        lambda target, **options: FakeSegmentor(""))
    target = list(extraction.get_config().segmentation.targets)[-1]
    assert extraction.extract_entities("tekst", target=target).entities
    with pytest.raises(HTTPException) as error:
        extraction.extract_entities("tekst", target="does-not-exist")
    assert error.value.status_code == 404


def test_extract_entities_passes_shape_options_and_related_entities(monkeypatch):
    created = []

    def create_segmentor(target, **options):
        created.append((target, options))
        return FakeSegmentor("")

    monkeypatch.setattr(extraction, "create_segmentor", create_segmentor)
    target = list(extraction.get_config().segmentation.targets)[-1]
    shape = "@prefix sh: <http://www.w3.org/ns/shacl#> ."
    node_shapes = ["http://example.org/shape/BesluitShape"]
    related = ["http://example.org/id/org/1"]
    context = [extraction.ExtractionContext(
        uri="http://example.org/id/behandeling/1",
        shape="https://data.vlaanderen.be/shacl/besluit-publicatie#BehandelingVanAgendapuntShape")]

    extraction.extract_entities("tekst", target=target, shape=shape, node_shapes=node_shapes,
                                related_entity_uris=related)
    extraction.extract_entities("tekst", target=target, shape=shape)
    extraction.extract_entities("tekst", target=target, related_entity_uris=related)
    extraction.extract_entities("tekst", target=target, context=context)

    assert created == [
        (target, {"shape": shape, "node_shapes": node_shapes, "related_entity_uris": related}),
        # A custom shape without a selection uses all node shapes in it
        (target, {"shape": shape, "node_shapes": []}),
        (target, {"related_entity_uris": related}),
        (target, {"context": context}),
    ]


def test_extract_request_parses_context_entries():
    request = extraction.ExtractionRequest.model_validate({
        "text": "tekst",
        "target": "entities",
        "context": [
            {"uri": "http://example.org/id/behandeling/1",
             "shape": "https://data.vlaanderen.be/shacl/besluit-publicatie#BehandelingVanAgendapuntShape"},
            {"uri": "http://example.org/id/besluit/1",
             "shapeTurtle": "@prefix sh: <http://www.w3.org/ns/shacl#> ."},
        ],
    })
    assert request.context[0].uri == "http://example.org/id/behandeling/1"
    assert request.context[0].shape == \
        "https://data.vlaanderen.be/shacl/besluit-publicatie#BehandelingVanAgendapuntShape"
    assert request.context[1].shapeTurtle.startswith("@prefix sh:")


def test_extract_entities_reports_an_invalid_shape(monkeypatch):
    def create_segmentor(target, **options):
        raise ValueError("No sh:NodeShape found in the given SHACL shape.")

    monkeypatch.setattr(extraction, "create_segmentor", create_segmentor)
    with pytest.raises(HTTPException) as error:
        extraction.extract_entities("tekst", shape="not turtle")
    assert error.value.status_code == 400
    assert "Could not load extraction shape" in error.value.detail


def test_extract_entities_skips_empty_text(monkeypatch):
    monkeypatch.setattr(extraction, "create_segmentor",
                        lambda target, **options: pytest.fail("empty text must not call the segmentor"))
    response = extraction.extract_entities("  \n ")
    assert response.entities == []
    assert response.turtle == ""


def test_extract_entities_caches_identical_requests(monkeypatch):
    created = []

    def create_segmentor(target, **options):
        segmentor = FakeSegmentor("")
        created.append(segmentor)
        return segmentor

    monkeypatch.setattr(extraction, "create_segmentor", create_segmentor)

    first = extraction.extract_entities("1. Een besluit.")
    second = extraction.extract_entities("1. Een besluit.")
    extraction.extract_entities("Andere tekst")
    extraction.extract_entities("1. Een besluit.", shape="@prefix sh: <http://www.w3.org/ns/shacl#> .")

    assert first == second
    assert [segmentor.calls[0]["text"] for segmentor in created] == [
        "1. Een besluit.",
        "Andere tekst",
        "1. Een besluit.",
    ]


def test_extract_entities_cache_evicts_least_recently_used(monkeypatch):
    monkeypatch.setattr(extraction, "EXTRACTION_CACHE_SIZE", 2)
    created = []

    def create_segmentor(target, **options):
        segmentor = FakeSegmentor("")
        created.append(segmentor)
        return segmentor

    monkeypatch.setattr(extraction, "create_segmentor", create_segmentor)

    for text in ("A", "B", "A", "C", "A", "B"):
        extraction.extract_entities(text)

    # A, B, C, then B again after it was evicted by C; the A before it is still cached
    assert [segmentor.calls[0]["text"] for segmentor in created] == ["A", "B", "C", "B"]
