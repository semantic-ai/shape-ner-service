"""
Tests of the span extraction without the LLM or the triplestore, on the lpdc-instance target of config/config.json:
how spans are resolved, which spans of a segmentation are candidates for which field, the annotations written for
them, and the task flow.

The shape comes from /config, so run it inside the service container:
    docker compose exec shape-ner-service sh -c 'cd /app && uv run --with pytest pytest tests/test_spans.py'
"""
import pytest
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCTERMS, PROV, RDF

from tests.support import TaskStub, annotate, capture_llm_calls

TARGET = "lpdc-instance"
OA = Namespace("http://www.w3.org/ns/oa#")
M8G = Namespace("http://data.europa.eu/m8g/")
CPSV = Namespace("http://purl.org/vocab/cpsv#")
PS = Namespace("http://vocab.belgif.be/ns/publicservice#")
LPDC = Namespace("https://productencatalogus.data.vlaanderen.be/ns/ipdc-lpdc#")
ELI = Namespace("http://data.europa.eu/eli/ontology#")
EXT = Namespace("http://mu.semte.ch/vocabularies/ext/")
INSTANCE = "https://productencatalogus.data.vlaanderen.be/ns/ipdc-lpdc#InstancePublicServiceSnapshot"
DECISION = "http://data.lblod.info/id/besluiten/test-1"

# A decision's prov:value, one article per line
TEXT = ("Artikel 1. De gemeenteraad keurt het retributiereglement voor het gebruik van de sporthal goed.\n"
        "Artikel 2. De retributie bedraagt 10 euro per uur voor verenigingen en 20 euro per uur voor particulieren.\n"
        "Artikel 3. Een aanvraag gebeurt via het \"e-loket\" van de gemeente, uiterlijk twee weken vooraf.\n")


@pytest.fixture(scope="module")
def segmentor():
    """The lpdc-instance target's segmentor, without an LLM: tests replay the answers they give."""
    from src.config import get_config
    from src.library.segmentors import LLMSegmentorWithShape
    segmentor = LLMSegmentorWithShape(get_config().segmentation.targets[TARGET], provider="ollama", model_name="replay")
    segmentor.LANGUAGE = "nl"
    return segmentor


def definition_of(segmentor, class_uri: str) -> dict:
    return next(d for d in segmentor.definitions if d["target_class"] == str(class_uri))


def key_of(segmentor, class_uri: str, path: str | None = None) -> str:
    definition = definition_of(segmentor, class_uri)
    if path is None:
        return definition["key"]
    return next(p["key"] for p in definition["properties"] if p["path"] == str(path))


def span(segmentor, index, first: str, last: str) -> dict:
    """A span as the LLM gives it: the numbers of the lines it runs from and to, with its first and last words."""
    _, line_offsets, source = index
    start = source.index(first)
    end = source.index(last, start) + len(last)

    def line_of(offset: int) -> int:
        return max(number for number, line_start in enumerate(line_offsets, start=1) if line_start <= offset)

    return {"start": line_of(start), "end": line_of(end - 1), "first": first, "last": last}


# Resolving spans

def test_an_anchor_with_a_corrected_typo_or_split_words_still_resolves(segmentor):
    text = "Iinwoners die een premie hebbentegemoet gezien krijgen 50 euro.\nDe aanvraag gebeurt schriftelijk.\n"
    index = segmentor._index_document(text)
    # "Inwoners" corrects the typo, "hebben tegemoet" splits the glued words
    start, end = segmentor._resolve_span(index, {"start": 1, "end": 1, "first": "Inwoners die",
                                                 "last": "hebben tegemoet gezien"}, "N1")
    assert text[start:end] == "Iinwoners die een premie hebbentegemoet gezien"
    # An anchor that is not in the line at all is still a problem
    found = segmentor._resolve_span(index, {"start": 2, "end": 2, "first": "Het college", "last": "schriftelijk."}, "N1")
    assert isinstance(found, str) and "does not start with" in found


# Candidate spans

def segment(segmentor, class_uri, key: str, start: int, end: int, properties: list[dict]) -> dict:
    definition = definition_of(segmentor, class_uri)
    return {"key": key, "shape": definition["uri"], "uri": f"http://example.org/{key}", "uuid": key,
            "text": TEXT[start:end], "start": start, "end": end, "properties": properties}


def value(path, start: int, end: int) -> dict:
    return {"path": str(path), "text": TEXT[start:end], "start": start, "end": end}


def offsets(text: str) -> tuple[int, int]:
    start = TEXT.index(text)
    return start, start + len(text)


def test_candidate_spans_are_the_fields_of_the_instance_and_the_items_it_refers_to(segmentor):
    from src.task.span_extraction import candidate_spans

    description = offsets("De gemeenteraad keurt het retributiereglement voor het gebruik van de sporthal goed.")
    cost = offsets("De retributie bedraagt 10 euro per uur voor verenigingen en 20 euro per uur voor particulieren.")
    cost_title = offsets("De retributie")
    procedure = offsets("Een aanvraag gebeurt via het \"e-loket\" van de gemeente, uiterlijk twee weken vooraf.")
    audience = offsets("verenigingen")
    concept = {"key": "P1", "shape": None, "class": "http://www.w3.org/2004/02/skos/core#Concept",
               "uri": "http://example.org/P1", "uuid": "P1", "text": TEXT[slice(*audience)],
               "start": audience[0], "end": audience[1], "properties": []}
    segments = [
        segment(segmentor, INSTANCE, "N1", 0, len(TEXT), [
            value(DCTERMS.description, *description),
            {"path": str(M8G.hasCost), "ref": "http://example.org/N2"},
            {"path": str(LPDC.targetAudience), "ref": concept["uri"]},
        ]),
        segment(segmentor, M8G.Cost, "N2", *cost, [value(DCTERMS.title, *cost_title),
                                                     value(DCTERMS.description, *cost)]),
        # The LLM left out the relation to this procedure: only cpsv:follows can refer to a cpsv:Rule
        segment(segmentor, CPSV.Rule, "N3", *procedure, [value(DCTERMS.description, *procedure)]),
        concept,
    ]

    spans = candidate_spans(segmentor, segments)

    assert [(span["predicate"], span["start"], span["end"]) for span in spans] == [
        (str(DCTERMS.description), *description),
        (str(M8G.hasCost), *cost),
        (str(LPDC.targetAudience), *audience),
        (str(CPSV.follows), *procedure),
    ]
    # The cost's own title and description are not candidates of their own: the whole cost is
    assert all(span["text"] == TEXT[span["start"]:span["end"]] for span in spans)


def test_a_nested_item_more_than_one_relation_can_refer_to_is_left_out_without_one(segmentor):
    from src.task.span_extraction import candidate_spans

    # A website can be the instance's rdfs:seeAlso or a procedure's lpdcExt:hasWebsite
    website = segment(segmentor, URIRef("http://schema.org/WebSite"), "N1", *offsets("\"e-loket\""), [])
    assert candidate_spans(segmentor, [website]) == []


# Annotations

def test_each_span_is_annotated_as_a_statement_on_the_decision():
    text = "Kost: 10 euro \"per uur\".\nNieuwe regel"
    spans = [{"predicate": str(M8G.hasCost), "text": text, "start": 3, "end": 3 + len(text),
              "text_predicate": str(PROV.value)}]
    annotations = annotate({"input": DECISION}, spans, TaskStub("http://example.org/task/1"))

    annotation = next(annotations.subjects(OA.motivatedBy, OA.linking))
    statement = annotations.value(annotation, OA.hasBody)
    assert annotations.value(statement, RDF.type) == RDF.Statement
    assert annotations.value(statement, RDF.subject) == URIRef(DECISION)
    assert annotations.value(statement, RDF.predicate) == M8G.hasCost
    assert annotations.value(statement, RDF.object) == Literal(text)
    target = annotations.value(annotation, OA.hasTarget)
    assert annotations.value(target, OA.hasSource) == URIRef(DECISION)
    selector = annotations.value(target, OA.hasSelector)
    assert (int(annotations.value(selector, OA.start)), int(annotations.value(selector, OA.end))) == (3, 3 + len(text))
    assert (URIRef("http://example.org/task/1"), URIRef("http://www.w3.org/ns/prov#generated"), annotation) in annotations


def test_each_annotation_names_the_property_its_offsets_are_in():
    spans = [{"predicate": str(DCTERMS.description), "text": "Retributiereglement", "start": 0, "end": 19,
              "text_predicate": str(PROV.value)},
             {"predicate": str(M8G.hasCost), "text": "10 euro", "start": 5, "end": 12,
              "text_predicate": str(ELI.title)}]
    annotations = annotate({"input": DECISION}, spans, TaskStub("http://example.org/task/1"))

    def text_predicate_of(field):
        statement = next(annotations.subjects(RDF.predicate, field))
        annotation = next(annotations.subjects(OA.hasBody, statement))
        return annotations.value(annotations.value(annotation, OA.hasTarget), EXT.propertyPathForText)

    assert text_predicate_of(DCTERMS.description) == PROV.value
    assert text_predicate_of(M8G.hasCost) == ELI.title


# Task flow

def answer(segmentor, index) -> dict:
    """What the LLM answers for TEXT: the instance, its description, a cost and a procedure."""
    return {"segments": [
        {"id": "N1", "shape": key_of(segmentor, INSTANCE), **span(segmentor, index, "Artikel 1.", "vooraf."),
         "properties": [
             {"property": key_of(segmentor, INSTANCE, DCTERMS.description),
              **span(segmentor, index, "De gemeenteraad keurt", "sporthal goed.")},
             {"property": key_of(segmentor, INSTANCE, M8G.hasCost), "ref": "N2"},
             {"property": key_of(segmentor, INSTANCE, CPSV.follows), "ref": "N3"},
         ]},
        {"id": "N2", "shape": key_of(segmentor, M8G.Cost),
         **span(segmentor, index, "De retributie", "particulieren."),
         "properties": [{"property": key_of(segmentor, M8G.Cost, DCTERMS.description),
                         **span(segmentor, index, "De retributie", "particulieren.")}]},
        {"id": "N3", "shape": key_of(segmentor, CPSV.Rule),
         **span(segmentor, index, "Een aanvraag", "vooraf."),
         "properties": [{"property": key_of(segmentor, CPSV.Rule, DCTERMS.description),
                         **span(segmentor, index, "Een aanvraag", "vooraf.")}]},
    ]}


def test_the_task_annotates_new_inputs_and_passes_all_inputs_forward(segmentor, monkeypatch):
    import src.task.span_extraction as task_module

    done = "http://data.lblod.info/id/besluiten/done"
    # A second prov:value with another tariff: article 1 is at the same offsets in both values, article 3 is not
    other = TEXT.replace("10 euro", "120 euro")
    calls = capture_llm_calls(segmentor, [answer(segmentor, segmentor._index_document(text)) for text in (TEXT, other)])
    task = task_module.SpanExtractionTask.__new__(task_module.SpanExtractionTask)
    task.task_uri = "http://example.org/task/flow"
    task.results_container_uris = []
    task.record_ai_call = lambda **call: None
    annotated: dict[str, list[dict]] = {}

    monkeypatch.setattr(task, "fetch_inputs", lambda: [DECISION, done])
    monkeypatch.setattr(task, "match_targets", lambda inputs: {resource: TARGET for resource in inputs})
    monkeypatch.setattr(task, "fetch_texts", lambda inputs, predicate: {DECISION: [TEXT, other], done: [TEXT]})
    monkeypatch.setattr(task, "fetch_annotated", lambda inputs: {done})
    monkeypatch.setattr(task, "annotate", lambda resource, spans: annotated.setdefault(resource, spans))
    monkeypatch.setattr(task, "create_output_container", lambda resource: f"container of {resource}")
    monkeypatch.setattr(task_module, "create_segmentor", lambda name: segmentor)

    task.process()

    procedure = "Een aanvraag gebeurt via het \"e-loket\" van de gemeente, uiterlijk twee weken vooraf."
    assert len(calls) == 2  # both values, and the input annotated before is not segmented again
    assert list(annotated) == [DECISION]
    # The shared article 1 once, articles 2 and 3 per value, each with offsets into its own value
    assert [(span["predicate"], span["text"]) for span in annotated[DECISION]] == [
        (str(DCTERMS.description), "De gemeenteraad keurt het retributiereglement voor het gebruik van de sporthal goed."),
        (str(M8G.hasCost), "De retributie bedraagt 10 euro per uur voor verenigingen en 20 euro per uur voor particulieren."),
        (str(CPSV.follows), procedure),
        (str(M8G.hasCost), "De retributie bedraagt 120 euro per uur voor verenigingen en 20 euro per uur voor particulieren."),
        (str(CPSV.follows), procedure),
    ]
    assert all(value[span["start"]:span["end"]] == span["text"]
               for value, span in zip([TEXT] * 3 + [other] * 2, annotated[DECISION]))
    assert all(span["text_predicate"] == str(PROV.value) for span in annotated[DECISION])
    assert task.results_container_uris == [f"container of {DECISION}", f"container of {done}"]


def test_several_passages_of_one_field_conform(segmentor):
    # A field can have several candidate passages: two descriptions in the same language do not violate the shape's
    # sh:uniqueLang, which the service ignores, so the first answer is the only one
    index = segmentor._index_document(TEXT)
    given = answer(segmentor, index)
    given["segments"][0]["properties"].append({"property": key_of(segmentor, INSTANCE, DCTERMS.description),
                                               **span(segmentor, index, "Artikel 2.", "particulieren.")})
    calls = capture_llm_calls(segmentor, [given])

    result = segmentor.segment_and_validate(TEXT, task=TaskStub("http://example.org/task/passages"))

    assert len(calls) == 1
    assert result["conforms"] and result["attempts"] == 1
    descriptions = [prop for prop in result["segments"][0]["properties"] if prop["path"] == str(DCTERMS.description)]
    assert len(descriptions) == 2


def test_the_candidate_instance_is_validated_against_the_shape(segmentor, monkeypatch):
    # The segmentation's entities are validated against the LPDC shape (and never written): a language its
    # sh:languageIn does not allow violates it, and the violation goes back to the LLM
    monkeypatch.setattr(segmentor, "LANGUAGE", "af")
    index = segmentor._index_document(TEXT)
    calls = capture_llm_calls(segmentor, [answer(segmentor, index)] * segmentor.MAX_ATTEMPTS)

    result = segmentor.segment_and_validate(TEXT, task=TaskStub("http://example.org/task/shacl"))

    assert len(calls) == segmentor.MAX_ATTEMPTS
    assert "LanguageIn" in calls[1]["user"]
    assert not result["conforms"] and result["violations"]
