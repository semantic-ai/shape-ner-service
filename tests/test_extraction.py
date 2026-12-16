import pytest
from fastapi import HTTPException

import src.extraction as extraction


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

    def segment_and_validate(self, text, task=None, target=None):
        self.calls.append({"text": text, "task": task, "target": target})
        return {"segments": [
            {"key": "N1", "shape": "http://example.org/shape/BesluitShape",
             "text": "1. Een besluit.", "start": 0, "end": 15},
            {"key": "N2", "shape": "http://example.org/shape/ArtikelShape",
             "text": "Artikel 1. Een artikel.", "start": 17, "end": 41},
            # A placeholder has no shape, only the class of the relation it fills
            {"key": "P1", "shape": None, "class": "http://xmlns.com/foaf/0.1/Document",
             "text": "de notulen", "start": 50, "end": 60},
        ]}


def test_extract_entities_returns_offsets_type_and_text(monkeypatch):
    created = []

    def create_segmentor(target):
        segmentor = FakeSegmentor("")
        created.append((target, segmentor))
        return segmentor

    monkeypatch.setattr(extraction, "create_segmentor", create_segmentor)
    text = "1. Een besluit.\n\nArtikel 1. Een artikel."

    entities = extraction.extract_entities(text)

    # The first configured target is the default; no task and no target resource are passed, so nothing is read or
    # written in the triplestore
    target, segmentor = created[0]
    assert target == next(iter(extraction.get_config().segmentation.targets))
    assert segmentor.calls == [{"text": text, "task": None, "target": None}]
    assert [entity.model_dump() for entity in entities] == [
        {"start": 0, "end": 15, "type": "http://example.org/ns#Besluit", "typeLabel": "Besluitvorming",
         "entityText": "1. Een besluit."},
        {"start": 17, "end": 41, "type": "http://example.org/ns#Artikel", "typeLabel": "Artikel",
         "entityText": "Artikel 1. Een artikel."},
        {"start": 50, "end": 60, "type": "http://xmlns.com/foaf/0.1/Document", "typeLabel": "Document",
         "entityText": "de notulen"},
    ]


def test_extract_entities_returns_utf16_offsets(monkeypatch):
    class EmojiSegmentor(FakeSegmentor):
        def segment_and_validate(self, text, task=None, target=None):
            start = text.index("besluit")
            return {"segments": [
                {"key": "N1", "shape": "http://example.org/shape/BesluitShape",
                 "text": "besluit", "start": start, "end": start + len("besluit")},
            ]}

    monkeypatch.setattr(extraction, "create_segmentor", lambda target: EmojiSegmentor(""))
    text = "😀 besluit"

    entities = extraction.extract_entities(text)

    # The emoji is one code point in Python but two UTF-16 code units in JavaScript
    assert [entity.model_dump() for entity in entities] == [
        {"start": 3, "end": 10, "type": "http://example.org/ns#Besluit", "typeLabel": "Besluitvorming",
         "entityText": "besluit"},
    ]


def test_extract_entities_accepts_a_configured_target(monkeypatch):
    monkeypatch.setattr(extraction, "create_segmentor", lambda target: FakeSegmentor(""))
    target = list(extraction.get_config().segmentation.targets)[-1]
    assert extraction.extract_entities("tekst", target=target)
    with pytest.raises(HTTPException) as error:
        extraction.extract_entities("tekst", target="does-not-exist")
    assert error.value.status_code == 404


def test_extract_entities_skips_empty_text(monkeypatch):
    monkeypatch.setattr(extraction, "create_segmentor",
                        lambda target: pytest.fail("empty text must not call the segmentor"))
    assert extraction.extract_entities("  \n ") == []
