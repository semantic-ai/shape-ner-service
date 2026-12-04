import uuid

from helpers import query, update, logger
from string import Template
from escape_helpers import sparql_escape_uri, sparql_escape_string

from decide_ai_service_base.task import DecisionTask
from decide_ai_service_base.sparql_config import get_prefixes_for_query, GRAPHS, AGENT_TYPES
from decide_ai_service_base.util import get_agent_uri
from decide_ai_service_base.annotation import RelationExtractionAnnotation

from ..config import get_config
from .dedup import get_existing_annotations

SPAN_COMPONENT = "http://lblod.data.gift/id/components/span-extraction/v1.0.0"
SPAN_EXTRACTION_OPERATION = "http://lblod.data.gift/id/jobs/concept/TaskOperation/lpdc-spans"


def create_segmentor(target_name: str):
    """The span extraction's segmentor, LLMSegmentorWithShape, for a target of the app config."""
    from ..library.segmentors import LLMSegmentorWithShape
    seg_config = get_config().segmentation
    return LLMSegmentorWithShape(
        seg_config.targets[target_name],
        provider=seg_config.llm.provider,
        model_name=seg_config.llm.model_name,
        api_key=seg_config.llm.api_key.get_secret_value() if seg_config.llm.api_key else None,
        base_url=seg_config.llm.base_url,
        temperature=seg_config.llm.temperature,
        max_retries=seg_config.llm.max_retries,
        retry_delay=seg_config.llm.retry_delay,
    )


def candidate_spans(segmentor, segments: list[dict]) -> list[dict]:
    """
    The spans of a segmentation that are candidates for a field, as {'predicate', 'text', 'start', 'end',
    'text_predicate'} (the property of the input holding the text), in document order and each (predicate, start, end)
    once:
    - a value of a root occurrence (one of a structure that no relation of the shape points to, e.g. the public
      service instance) is a candidate for its property, e.g. dct:description;
    - an occurrence or passage a relation refers to (e.g. a cost, a requirement, or the passage that mentions a
      target audience) is, as a whole, a candidate for that relation, e.g. m8g:hasCost. Its own values are not
      candidates of their own: the whole item is.
    The segmentation's entities themselves are never written: they only describe where the spans are.
    """
    referable = {prop["class"] for definition in segmentor.definitions for prop in definition["properties"]
                 if prop["class"]}
    by_uri = {segment["uri"]: segment for segment in segments}
    text_predicate = str(segmentor.text_predicate)
    spans: dict[tuple, dict] = {}

    def add(predicate: str, text: str, start: int, end: int) -> None:
        spans.setdefault((predicate, start, end), {"predicate": predicate, "text": text, "start": start, "end": end,
                                                   "text_predicate": text_predicate})

    referred = set()
    for segment in segments:
        for prop in segment["properties"]:
            item = by_uri.get(prop.get("ref"))
            if item is not None:
                referred.add(item["uri"])
                add(prop["path"], item["text"], item["start"], item["end"])

    for segment in segments:
        if not segment["shape"]:
            continue  # a placeholder: only a candidate through the relation that refers to it
        target_class = segmentor.target_classes.get(segment["shape"])
        is_root = not referable & segmentor._superclasses(target_class or "")
        if is_root:
            for prop in segment["properties"]:
                if "ref" not in prop:
                    add(prop["path"], prop["text"], prop["start"], prop["end"])
        elif segment["uri"] not in referred:
            # A nested item no relation refers to, e.g. when the LLM left out the relation after all its attempts: it
            # is a candidate for the one relation that can refer to it, if there is only one
            paths = {prop["path"] for definition in segmentor.definitions for prop in definition["properties"]
                     if prop["class"] and prop["class"] in segmentor._superclasses(target_class or "")}
            if len(paths) == 1:
                add(paths.pop(), segment["text"], segment["start"], segment["end"])
            else:
                logger.warning(f"Leaving out {segment['key']}: no relation refers to it, and it could be any of "
                               f"{sorted(paths)}")

    return sorted(spans.values(), key=lambda span: (span["start"], -span["end"], span["predicate"]))


class SpanAnnotation(RelationExtractionAnnotation):
    """A RelationExtractionAnnotation whose target also names the property of the source its offsets are in."""

    def __init__(self, *args, text_predicate: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.text_predicate = text_predicate

    def _build_selector_parts(self, specific_resources_uri: str, uri: str):
        selector_part, selector_filter = super()._build_selector_parts(specific_resources_uri, uri)
        selector_part += f"\n{specific_resources_uri} ext:propertyPathForText {sparql_escape_uri(self.text_predicate)} ."
        return selector_part, selector_filter


class SpanExtractionTask(DecisionTask):
    """
    Find the spans in the text of each input of the task that are candidates for a field of the target's SHACL shape
    (see segmentation.targets in the app config, and LLMSegmentorWithShape), and annotate each on the input: an
    oa:Annotation (oa:linking) whose body is the statement <input> <field> "span text", targeting the span's position
    in the input's text. Nothing else is written: which spans to use is left to the user.
    """

    __task_type__ = SPAN_EXTRACTION_OPERATION

    def fetch_inputs(self) -> list[str]:
        """The resources in the task's input container."""
        q = Template(
            get_prefixes_for_query("task") +
            f"""
            SELECT DISTINCT ?resource WHERE {{
            GRAPH {sparql_escape_uri(GRAPHS["jobs"])} {{
                $task task:inputContainer ?container .
            }}

            GRAPH {sparql_escape_uri(GRAPHS["data_containers"])} {{
                ?container task:hasResource ?resource .
            }}
            }}
            """
        ).substitute(task=sparql_escape_uri(self.task_uri))

        bindings = query(q, sudo=True).get("results", {}).get("bindings", [])
        return [b["resource"]["value"] for b in bindings]

    def match_targets(self, inputs: list[str]) -> dict[str, str]:
        """
        The target of each input: the first target, in the order of the app config, whose target_filter matches it.
        Inputs no target matches are left out.
        """
        targets: dict[str, str] = {}
        for name, target in get_config().segmentation.targets.items():
            remaining = [resource for resource in inputs if resource not in targets]
            if not remaining:
                break
            q = (
                f"{target.prefixes}\n"
                f"SELECT DISTINCT ?target WHERE {{\n"
                f"  VALUES ?target {{ {' '.join(sparql_escape_uri(resource) for resource in remaining)} }}\n"
                f"  {target.target_filter}\n"
                f"}}"
            )
            for b in query(q, sudo=True).get("results", {}).get("bindings", []):
                targets.setdefault(b["target"]["value"], name)
        return targets

    def fetch_texts(self, inputs: list[str], text_predicate: str) -> dict[str, list[str]]:
        """The texts of each input: its values of the target's text_predicate, in any graph."""
        q = f"""
            SELECT DISTINCT ?resource ?text WHERE {{
            VALUES ?resource {{ {" ".join(sparql_escape_uri(resource) for resource in inputs)} }}
            GRAPH ?g {{
                ?resource {sparql_escape_uri(text_predicate)} ?text .
            }}
            }}
            """
        texts: dict[str, list[str]] = {}
        for b in query(q, sudo=True).get("results", {}).get("bindings", []):
            texts.setdefault(b["resource"]["value"], []).append(b["text"]["value"])
        return texts

    def fetch_annotated(self, inputs: list[str]) -> set[str]:
        """The inputs annotated before: the AI graph already holds annotations of this component on them."""
        return set(get_existing_annotations(inputs, get_agent_uri(SPAN_COMPONENT)))

    def annotate(self, resource: str, spans: list[dict]) -> list[str]:
        """
        Annotate each span on the resource whose text it was found in: an oa:Annotation (oa:linking) with as body the
        rdf:Statement <resource> <field> "span text", and as target the resource with the span's position in its text
        and the property holding that text (ext:propertyPathForText). Returns their URIs.
        """
        return [
            SpanAnnotation(
                subject=resource,
                predicate=sparql_escape_uri(span["predicate"]),
                obj=sparql_escape_string(span["text"]),
                activity_id=self.task_uri,
                source_uri=resource,
                start=span["start"],
                end=span["end"],
                agent=get_agent_uri(SPAN_COMPONENT),
                agent_type=AGENT_TYPES["ai_component"],
                text_predicate=span["text_predicate"],
            ).add_to_triplestore_if_not_exists()
            for span in spans
        ]

    def create_output_container(self, resource: str) -> str:
        """Create an output data container holding the resource; returns its URI."""
        container_id = str(uuid.uuid4())
        container_uri = f"http://data.lblod.info/id/data-container/{container_id}"

        q = Template(
            get_prefixes_for_query("task", "nfo", "mu") +
            f"""
            INSERT DATA {{
            GRAPH {sparql_escape_uri(GRAPHS["data_containers"])} {{
                $container a nfo:DataContainer ;
                    mu:uuid $uuid ;
                    task:hasResource $resource .
            }}
            }}
            """
        ).substitute(
            container=sparql_escape_uri(container_uri),
            uuid=sparql_escape_string(container_id),
            resource=sparql_escape_uri(resource)
        )

        update(q, sudo=True)
        return container_uri

    def process(self):
        """
        Annotate the candidate spans of each input that a target applies to, and pass the input forward.
        """
        inputs = self.fetch_inputs()
        targets = self.match_targets(inputs)
        for resource in inputs:
            if resource not in targets:
                logger.info(f"No target applies to input {resource} of task {self.task_uri}, skipping it")
        if not targets:
            logger.warning(f"No target applies to any input of task {self.task_uri}")
            return
        skipped_empty = 0

        for name in dict.fromkeys(targets.values()):
            resources = [resource for resource in inputs if targets.get(resource) == name]
            # The shape and the worked example are loaded once per target
            segmentor = create_segmentor(name)
            texts = self.fetch_texts(resources, str(segmentor.text_predicate))

            # Inputs annotated before are passed forward without asking the LLM again
            already_annotated = self.fetch_annotated(resources)
            if already_annotated:
                logger.info(
                    f"{len(already_annotated)} of {len(resources)} "
                    f"inputs of target {name} were already annotated, skipping those")

            for resource in resources:
                if resource in already_annotated:
                    logger.info(f"Input {resource} was already annotated, passing it forward without annotating it again")
                    self.results_container_uris.append(
                        self.create_output_container(resource))
                    continue

                values = [text for text in texts.get(resource, []) if text.strip()]
                if not values:
                    logger.warning(
                        f"No content available for span extraction on {resource}"
                    )
                    skipped_empty += 1
                    continue

                logger.info(f"Extracting the candidate spans of {resource} (target {name})")
                # A span two values share at the same offsets is annotated once
                spans: dict[tuple, dict] = {}
                for text in values:
                    result = segmentor.segment_and_validate(text, task=self)
                    if not result["conforms"] or result["unlocated"]:
                        logger.warning(
                            f"Annotating the spans of {resource} with problems: "
                            f"{len(result['violations'])} violations, {len(result['unlocated'])} problems in the answer")
                    for span in candidate_spans(segmentor, result["segments"]):
                        spans.setdefault((span["predicate"], span["text"], span["start"], span["end"]), span)
                annotations = self.annotate(resource, list(spans.values()))
                logger.info(f"Annotated {len(annotations)} candidate spans on {resource}")

                self.results_container_uris.append(
                    self.create_output_container(resource))

        if skipped_empty == len(targets):
            raise RuntimeError(
                f"Span extraction task {self.task_uri}: "
                f"all {len(targets)} inputs had empty content, "
                f"nothing was processed"
            )
