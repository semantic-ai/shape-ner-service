"""
Tests of LLMSegmentorWithShape itself, without the LLM: the prompt it builds from the shape, the numbered-document index
its spans are resolved from, and how it turns an answer into entities. What a segmentation must produce is tested per
case in tests/test_segmentation_cases.py.

The shape and the worked example come from segmentation.targets in config/config.json (shapes in config/shapes/ and
examples in config/examples/, mounted at /config), so run it inside the service container:
    docker compose exec shape-ner-service sh -c 'cd /app && uv run --with pytest pytest'
To debug, start it under debugpy and attach with "Attach to pytest (Docker)" in .vscode/launch.json:
    docker compose exec shape-ner-service sh -c 'cd /app && uv run --with pytest python -m debugpy --listen 0.0.0.0:5679 --wait-for-client -m pytest'
"""
import pytest
from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import DCTERMS, RDF, SH, SKOS

LPDC = Namespace("https://productencatalogus.data.vlaanderen.be/ns/ipdc-lpdc#")
M8G = Namespace("http://data.europa.eu/m8g/")
SCHEMA = Namespace("http://schema.org/")


@pytest.fixture(scope="module")
def offline_segmentor():
    """A segmentor that never calls the LLM, so it needs no API key."""
    from tests.support import case_segmentor
    return case_segmentor(record=False)


# The document the span-resolution tests resolve spans in: a short decision, with blank lines
SPANS_TEXT = ("Uittreksel\n\n1. Invoeren van een parkeerverbod.\n\nVerantwoording\nDe straat is te smal.\n\nBESLIST:\n"
              "Artikel 1. Invoeren van een parkeerverbod in de Kerkstraat.\n\n"
              "Artikel 2. Dit besluit treedt in werking.")


def test_the_document_is_indexed_line_by_line(offline_segmentor):
    # Every line is rendered with its 1-based number, and line_offsets[n - 1] is where line n starts in the source
    # the LLM saw; blank lines are numbered too, and the newline at the end adds no empty line
    rendered, line_offsets, source = offline_segmentor._index_document(SPANS_TEXT)
    assert source == SPANS_TEXT
    assert rendered == "\n".join(f"{number:>4}| {line}" for number, line in enumerate(SPANS_TEXT.split("\n"), 1))
    assert line_offsets == [0, 11, 12, 47, 48, 63, 85, 86, 95, 155, 156]
    assert rendered.startswith("   1| Uittreksel\n   2| \n   3| 1. Invoeren van een parkeerverbod.")


def test_the_indexed_document_survives_line_endings(offline_segmentor):
    s = offline_segmentor
    # A \r stays part of its line, and the final newline does not add an empty line
    rendered, line_offsets, source = s._index_document("één\r\ntwee\r\n")
    assert source == "één\r\ntwee\r\n"
    assert rendered == "   1| één\r\n   2| twee\r"
    assert line_offsets == [0, 5]


def test_a_span_is_resolved_from_line_numbers_and_anchors(offline_segmentor):
    # The line numbers slice the document's lines; the verbatim words at the start and end of the span ("first",
    # "last") pin down where in the first and last non-blank line it starts and ends, so the offsets are exact
    s = offline_segmentor
    index = s._index_document(SPANS_TEXT)
    # One whole line
    found = s._resolve_span(index, {"start": 9, "end": 9, "first": "Artikel 1.", "last": "Kerkstraat."}, "N3")
    assert found == (SPANS_TEXT.index("Artikel 1."), SPANS_TEXT.index("Kerkstraat.") + len("Kerkstraat."))
    assert SPANS_TEXT[found[0]:found[1]] == "Artikel 1. Invoeren van een parkeerverbod in de Kerkstraat."
    # Several lines, blank ones included; a range that starts on a blank line starts at its first non-blank line
    found = s._resolve_span(index, {"start": 2, "end": 8, "first": "1.", "last": "BESLIST:"}, "N1")
    assert SPANS_TEXT[found[0]:found[1]] == ("1. Invoeren van een parkeerverbod.\n\nVerantwoording\n"
                                             "De straat is te smal.\n\nBESLIST:")
    # Line numbers that arrive as strings are coerced
    found = s._resolve_span(index, {"start": "9", "end": "9", "first": "Artikel 1.", "last": "Kerkstraat."}, "N3")
    assert SPANS_TEXT[found[0]:found[1]] == "Artikel 1. Invoeren van een parkeerverbod in de Kerkstraat."


def test_anchors_pin_a_span_down_inside_its_lines(offline_segmentor):
    # A value that starts or ends in the middle of a line, one that runs into the next line, and a one-word value
    # ("first" == "last")
    s = offline_segmentor
    index = s._index_document(SPANS_TEXT)
    found = s._resolve_span(index, {"start": 9, "end": 9, "first": "Invoeren van", "last": "Kerkstraat."}, "N3")
    assert SPANS_TEXT[found[0]:found[1]] == "Invoeren van een parkeerverbod in de Kerkstraat."
    found = s._resolve_span(index, {"start": 5, "end": 6, "first": "Verantwoording", "last": "smal."}, "N1")
    assert SPANS_TEXT[found[0]:found[1]] == "Verantwoording\nDe straat is te smal."
    found = s._resolve_span(index, {"start": 9, "end": 9, "first": "1", "last": "1"}, "N3")
    assert SPANS_TEXT[found[0]:found[1]] == "1"


def test_anchors_are_matched_as_literal_text(offline_segmentor):
    # The anchors are matched as the words they are: regex characters in them are literal, and a non-ASCII symbol
    # (see _token_pattern) matches any symbol
    s = offline_segmentor
    text = "Zoek (alle) [drie] woorden.\nVerder."
    found = s._resolve_span(s._index_document(text),
                            {"start": 1, "end": 1, "first": "Zoek (alle)", "last": "[drie] woorden."}, "N1")
    assert text[found[0]:found[1]] == "Zoek (alle) [drie] woorden."
    text = "• Punt één.\nVerder."
    found = s._resolve_span(s._index_document(text), {"start": 1, "end": 1, "first": "· Punt", "last": "één."}, "N1")
    assert text[found[0]:found[1]] == "• Punt één."


def test_line_numbers_that_do_not_pin_a_span_down_are_a_problem(offline_segmentor):
    # Every problem is a string, phrased with the key the LLM knows the span by, so that the feedback loop can
    # correct the answer
    s = offline_segmentor
    index = s._index_document(SPANS_TEXT)
    problems = [
        s._resolve_span(index, {"start": 0, "end": 9, "first": "Artikel", "last": "Kerkstraat."}, "N1"),
        s._resolve_span(index, {"start": 9, "end": 12, "first": "Artikel", "last": "Kerkstraat."}, "N1"),
        s._resolve_span(index, {"start": 9, "end": 3, "first": "Artikel", "last": "Kerkstraat."}, "N1"),
        s._resolve_span(index, {"start": "nine", "end": 9, "first": "Artikel", "last": "Kerkstraat."}, "N1"),
        s._resolve_span(index, {"start": 9, "end": None, "first": "Artikel", "last": "Kerkstraat."}, "N1"),
        s._resolve_span(index, {"start": 10, "end": 10, "first": "Artikel", "last": "Kerkstraat."}, "N1"),
        s._resolve_span(index, {"start": 9, "end": 9}, "N1"),
        s._resolve_span(index, {"start": 9, "end": 9, "first": "Artikel 1.", "last": ""}, "N1"),
        s._resolve_span(index, {"start": 9, "end": 9, "first": 1, "last": "Kerkstraat."}, "N1"),
        s._resolve_span(index, {"start": 9, "end": 9, "first": "Uittreksel", "last": "Kerkstraat."}, "N1"),
        s._resolve_span(index, {"start": 9, "end": 9, "first": "Artikel 1.", "last": "werking"}, "N1"),
        # Anchors that overlap the wrong way around would resolve to a span that contradicts them: it would not
        # start with "first" or not end with "last"
        s._resolve_span(index, {"start": 9, "end": 9, "first": "Artikel 1.", "last": "Artikel"}, "N1"),
        s._resolve_span(s._index_document("ab"), {"start": 1, "end": 1, "first": "b", "last": "ab"}, "N1"),
        # An anchor is matched in its own line: words that run over a line break do not match
        s._resolve_span(index, {"start": 8, "end": 9, "first": "BESLIST: Artikel", "last": "Kerkstraat."}, "N1"),
    ]
    assert all(isinstance(problem, str) and problem.startswith("N1") for problem in problems)
    assert any("outside the document" in problem for problem in problems)
    assert any("reversed" in problem for problem in problems)
    assert any("must be the numbers of the lines" in problem for problem in problems)
    assert any("are blank" in problem for problem in problems)
    assert any("must be a few verbatim words" in problem for problem in problems)
    assert sum("does not start with" in problem for problem in problems) == 2
    assert sum("does not end with" in problem for problem in problems) == 1
    assert sum("does not come before" in problem for problem in problems) == 2
    # A property's key phrases the problem too
    problem = s._resolve_span(index, {"start": 99, "end": 99, "first": "a", "last": "a"}, "N1, property S1.P4")
    assert problem.startswith("N1, property S1.P4")


def test_properties_that_need_an_iri_are_left_out(segmentor):
    # An IRI value that is not a relation to an entity (no sh:class) cannot be taken from the text
    graph = segmentor.shape_graph
    for definition in segmentor.definitions:
        for prop_node in graph.objects(URIRef(definition["uri"]), SH.property):
            path = graph.value(prop_node, SH.path)
            if graph.value(prop_node, SH.nodeKind) in segmentor.IRI_NODE_KINDS and graph.value(prop_node, SH["class"]) is None:
                assert str(path) not in {p["path"] for p in definition["properties"]}
                assert f"path <{path}>" not in segmentor.system_prompt


def keys_of(definition: dict) -> dict:
    """The prompt key of each property of a structure, by its path."""
    return {prop["path"]: prop["key"] for prop in definition["properties"]}


def test_unresolvable_spans_in_an_answer_are_problems(offline_segmentor):
    # A segment without anchors, and a property value whose anchors are not in its lines, are problems phrased with
    # the keys the LLM knows them by; a property that is only a ref needs no span
    s = offline_segmentor
    instance, cost = (s.definitions_by_class[str(c)] for c in (LPDC.InstancePublicServiceSnapshot, M8G.Cost))
    key = keys_of(instance)
    description, has_cost = key[str(DCTERMS.description)], key[str(M8G.hasCost)]
    text = "Retributiereglement\n\nDe retributie bedraagt 10 euro."
    answer = {"segments": [
        {"id": "N1", "shape": instance["key"], "start": 1, "end": 1,
         "first": "Retributiereglement", "last": "Retributiereglement",
         "properties": [{"property": description, "start": 1, "end": 1, "first": "De retributie", "last": "euro."},
                        {"property": has_cost, "ref": "N2"}]},
        {"id": "N2", "shape": cost["key"], "start": 3, "end": 3, "first": "De retributie", "last": "euro."},
        {"id": "N3", "shape": cost["key"], "start": 3, "end": 3},
    ]}

    problems = []
    segments = s._segments_from_answer(s._index_document(text), answer, problems, {"language": "nl"})

    assert [segment["key"] for segment in segments] == ["N1", "N2"]
    assert any(problem.startswith(f"N1, property {description}") and "does not start with" in problem
               for problem in problems)
    assert any(problem.startswith("N3") and '"first" and "last"' in problem for problem in problems)
    # The ref-only property still refers to the occurrence it names, and the unresolvable value is left out
    assert [(prop["path"], prop.get("ref")) for prop in segments[0]["properties"]] == \
        [(str(M8G.hasCost), segments[1]["uri"])]


def test_typed_values_and_values_outside_their_occurrence(offline_segmentor):
    # A typed property (e.g. a date and time) gets its value in the form of its datatype, besides the text it is read
    # from; a value only elsewhere in the document is found there
    s = offline_segmentor
    instance = s.definitions_by_class[str(LPDC.InstancePublicServiceSnapshot)]
    key = keys_of(instance)
    starts, description = key[str(SCHEMA.availabilityStarts)], key[str(DCTERMS.description)]
    text = "Retributiereglement\n\nvanaf 1 januari 2026\n\n__________\n\nDe bibliotheek leent boeken uit."
    index = s._index_document(text)
    # The numbered lines: 1 "Retributiereglement", 3 "vanaf 1 januari 2026", 7 "De bibliotheek ..."
    date = {"property": starts, "start": 3, "end": 3, "first": "1 januari", "last": "2026"}
    occurrence = {"id": "N1", "shape": instance["key"], "start": 1, "end": 3,
                  "first": "Retributiereglement", "last": "2026",
                  "properties": [{**date, "value": "2026-01-01T00:00:00"},
                                 {"property": description, "start": 7, "end": 7, "first": "De bibliotheek",
                                  "last": "uit."}]}
    context = {"language": "nl"}

    problems = []
    segments = s._segments_from_answer(index, {"segments": [occurrence]}, problems, context)
    assert problems == []
    assert [prop["text"] for prop in segments[0]["properties"]] == ["1 januari 2026", "De bibliotheek leent boeken uit."]
    graph = Graph().parse(data=s.to_turtle(segments), format="turtle")
    entity = URIRef(segments[0]["uri"])
    value = graph.value(entity, SCHEMA.availabilityStarts)
    assert (str(value), str(value.datatype)) == ("2026-01-01T00:00:00", "http://www.w3.org/2001/XMLSchema#dateTime")
    assert str(graph.value(entity, DCTERMS.description)) == "De bibliotheek leent boeken uit."

    for wrong in ({**date, "value": "1 januari 2026"}, date):
        problems = []
        s._segments_from_answer(index, {"segments": [{**occurrence, "properties": [wrong]}]}, problems, context)
        assert any(f"property {starts}: needs a \"value\"" in problem for problem in problems)


def test_a_relation_out_of_scope_can_be_a_placeholder_per_passage(offline_segmentor):
    # With placeholders, a relation to a class no structure in scope is of (e.g. a target audience, a skos:Concept) can
    # be given as the span of the passage that mentions it: a new entity of that class, one per distinct passage
    from src.config import get_config
    from src.library.segmentors import LLMSegmentorWithShape
    s = offline_segmentor
    assert s.placeholders and "give the span of the text that mentions it" in s.system_prompt
    # The output contract shows such a relation: a span without "ref"
    passage = '{"property": "<relation property key>", "start": 20, "end": 20,'
    assert passage in s.system_prompt and "<PLACEHOLDER CONTRACT>" not in s.system_prompt
    instance = s.definitions_by_class[str(LPDC.InstancePublicServiceSnapshot)]
    key = keys_of(instance)
    audience, level = key[str(LPDC.targetAudience)], key[str(LPDC.competentAuthorityLevel)]
    text = "Retributiereglement\n\nvoor inwoners van de gemeente\n\nhet lokale bestuur"
    index = s._index_document(text)
    # The numbered lines: 1 "Retributiereglement", 3 "voor inwoners ...", 5 "het lokale bestuur"
    inwoners = {"property": audience, "start": 3, "end": 3, "first": "voor inwoners", "last": "gemeente"}
    occurrence = {"id": "N1", "shape": instance["key"], "start": 1, "end": 5,
                  "first": "Retributiereglement", "last": "bestuur",
                  "properties": [inwoners,
                                 # The LLM may also give "ref": "span" with the passage
                                 {**inwoners, "ref": "span"},
                                 {"property": level, "start": 5, "end": 5, "first": "het lokale", "last": "bestuur"}]}
    context = {"language": "nl"}

    problems = []
    segments = s._segments_from_answer(index, {"segments": [occurrence]}, problems, context)
    assert problems == []
    placeholders = [segment for segment in segments if not segment["shape"]]
    assert [p["text"] for p in placeholders] == ["voor inwoners van de gemeente", "het lokale bestuur"]
    graph = Graph().parse(data=s.to_turtle(segments), format="turtle")
    for placeholder in placeholders:
        assert (URIRef(placeholder["uri"]), RDF.type, SKOS.Concept) in graph
        assert placeholder["uri"].startswith("http://data.lblod.info/id/concept/")
    instance_uri = URIRef(next(segment["uri"] for segment in segments if segment["shape"]))
    assert len(set(graph.objects(instance_uri, LPDC.targetAudience))) == 1

    # A passage whose span does not resolve is a problem, and no placeholder
    problems = []
    segments = s._segments_from_answer(
        index, {"segments": [{**occurrence, "properties": [{**inwoners, "first": "het lokale"}]}]}, problems, context)
    assert [segment for segment in segments if not segment["shape"]] == []
    assert any(problem.startswith(f"N1, property {audience}") and "does not start with" in problem
               for problem in problems)

    # Without placeholders, the relation needs a ref
    target = get_config().segmentation.targets["lpdc-instance"].model_copy(update={"placeholders": False})
    without = LLMSegmentorWithShape(target, provider="ollama", model_name="replay")
    assert passage not in without.system_prompt and "<PLACEHOLDER CONTRACT>" not in without.system_prompt
    problems = []
    without._segments_from_answer(index, {"segments": [occurrence]}, problems, context)
    assert any(f"property {audience}: relation needs a \"ref\"" in problem for problem in problems)


def test_a_relation_says_what_it_can_refer_to_and_is_checked_on_it(offline_segmentor):
    # A relation says which structure in scope can be what it refers to; a ref to an occurrence of another class, or
    # to the occurrence itself, is a problem that says it again
    s = offline_segmentor
    instance, cost = (s.definitions_by_class[str(c)] for c in (LPDC.InstancePublicServiceSnapshot, M8G.Cost))
    has_cost = next(prop for prop in instance["properties"] if prop["path"] == str(M8G.hasCost))
    assert f'relation to an instance of <{M8G.Cost}>: give the "ref" of an {cost["key"]} occurrence' in s.system_prompt
    assert s._relation_hint(has_cost) == f'give the "ref" of an {cost["key"]} occurrence'

    text = "1. Een dienst.\n\n2. Een andere dienst."
    answer = {"segments": [
        {"id": "N1", "shape": instance["key"], "start": 1, "end": 1, "first": "1.", "last": "dienst.",
         "properties": [{"property": has_cost["key"], "ref": "N1"}]},
        {"id": "N2", "shape": instance["key"], "start": 3, "end": 3, "first": "2.", "last": "dienst.",
         "properties": [{"property": has_cost["key"], "ref": "N1"}]},
    ]}
    problems = []
    segments = s._segments_from_answer(s._index_document(text), answer, problems, {"language": "nl"})
    assert all("ref" not in prop for segment in segments for prop in segment["properties"])
    assert f"N1, property {has_cost['key']}: a relation never refers to the occurrence itself; give the \"ref\" of an " \
           f"{cost['key']} occurrence" in problems
    assert f"N2, property {has_cost['key']}: N1 is not an instance of <{M8G.Cost}>; give the \"ref\" of an " \
           f"{cost['key']} occurrence" in problems


