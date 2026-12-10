# Shape-ner-service for LPDC

Finds the passages in an OSLO decision (`besluit:Besluit` or `besluit:Artikel`) or an uploaded LPDC source document
(`lpdc:SourceDocument`) that are candidates for the fields of an LPDC public service instance
([instantie shape](config/shapes/instantie-shape.ttl), all fields), and annotates them on the decision or document.
The LPDC frontend highlights them, and the user decides whether to copy a passage into a field: the service itself
creates no instance or other resource.

## Input

A task of operation `http://lblod.data.gift/id/jobs/concept/TaskOperation/lpdc-spans`, whose input container holds
the decisions and source documents. The text of a decision is its `prov:value`: the operative part of the decision,
with the text of its articles. The motivation (`besluit:motivering`) is not in it. The text of a source document is its
`lpdc:extractedHtml`, the HTML that lpdc-document-to-html-service made of the uploaded file, one block element per
line. A resource in the input container that is neither is skipped.

A decision has one `prov:value` (besluit-publicatie). If it has several anyway, each is segmented and annotated with
offsets into that value. A passage that several values have at the same offsets is annotated once.

## What it does

For each decision, an LLM finds the instance and the items the instance shape describes (e.g. its costs, its
requirements) and the values of their properties. The service then:

- locates every value verbatim in the text, as exact character offsets into the literal;
- turns the answer into a candidate instance in memory and validates it against the shape. A passage it cannot locate
  and a shape violation are both problems: the LLM gets them and tries again, at most three attempts in all, and the
  answer with the fewest problems is used. The candidate is never written. A field can have several candidate
  passages, so the minimum and maximum counts and one value per language (`sh:uniqueLang`) are not checked;
- annotates each candidate span on the decision (see [Output](#output)).

The decision itself is never changed. A decision that already has annotations of this service in the AI graph is
passed forward without asking the LLM again; to process it again, delete those annotations.

## Output

One `oa:Annotation` per candidate span, written to the AI graph (`AI_GRAPH`) with a subclass of
`RelationExtractionAnnotation` of decide-ai-service-base that adds `ext:propertyPathForText`:

```turtle
<annotation> a oa:Annotation ;
    oa:motivatedBy oa:linking ;
    oa:hasBody <statement> ;
    oa:hasTarget <target> .
<statement> a rdf:Statement ;
    rdf:subject <decision> ;
    rdf:predicate m8g:hasCost ;                         # the field the span is a candidate for
    rdf:object "De retributie bedraagt 10 euro ..." .   # the span text
<target> a oa:SpecificResource ;
    oa:hasSource <decision> ;                           # the decision holding the span
    ext:propertyPathForText prov:value ;                # the property of the decision whose text holds the span
    oa:hasSelector [ a oa:TextPositionSelector ; oa:start 97 ; oa:end 192 ] .
<task> a prov:Activity ; prov:generated <annotation> ; prov:wasAssociatedWith <agent of this service> .
```

The predicate is the field:

- a value of the instance (a structure no relation of the shape refers to) is a candidate for its property, e.g.
  `dct:title`, `dct:description`, `lpdcExt:exception`, `schema:startDate`;
- a nested item (a cost, requirement, evidence, procedure, financial advantage, website, contact point, address or
  legal resource) is, as a whole, a candidate for the relation that refers to it, e.g. `m8g:hasCost`,
  `ps:hasRequirement`, `m8g:hasSupportingEvidence`, `cpsv:follows`. If the user accepts it, the whole passage becomes
  the description of that item. It is not split further into the item's own title and description;
- a code list or organisation field (e.g. `lpdcExt:targetAudience`, `m8g:hasCompetentAuthority`) is a candidate for
  the passage that mentions it; it is not mapped to a concept.

The offsets refer to the literal of the property in `ext:propertyPathForText`: the target's `text_predicate`, so
`prov:value` for a decision and `lpdc:extractedHtml` for a source document. In the HTML they are offsets into the
markup, so a span over several paragraphs includes their tags.

The task is `SpanExtractionTask` in [src/task/span_extraction.py](src/task/span_extraction.py); its segmentor is
`LLMSegmentorWithShape` in [src/library/segmentors.py](src/library/segmentors.py).

## Requirements

- Docker and Docker Compose
- A stack with the triplestore and a delta-notifier that calls `POST /delta` when tasks are scheduled; locally the
  LPDC stack (app-lpdc-digitaal-loket), whose Docker network `app-lpdc-digitaal-loket_default` the service joins
- An API key for the configured LLM provider

## Quick start

Put the API key in a `docker-compose.override.yml` (ignored by git, so the key is never committed):
```yaml
services:
  shape-ner-service:
    environment:
      SEGMENTATION__LLM__API_KEY: "..."
```
and start the service:
```bash
docker compose up
```

The service listens on host port 8086 (see `docker-compose.yaml`). The delta-notifier calls `POST /delta` when tasks
are scheduled.

## API endpoints

- `POST /delta` - Receive delta notifications for task processing
- `GET /task/operations` - List available task operations
- `POST /test/job` - **Development only** (`MODE=development`). Inserts a busy job with one scheduled `lpdc-spans`
  task, whose input container holds the given decisions or source documents. Body: `target_nodes`, their URIs:
  ```bash
  curl -X POST localhost:8086/test/job -H 'Content-Type: application/json' \
    -d '{"target_nodes": ["http://data.lblod.info/id/besluiten/<uuid>"]}'
  ```
  They and their text must be in the triplestore. Follow the task's `adms:status` in the jobs graph,
  and find the annotations in the AI graph:
  ```sparql
  PREFIX oa: <http://www.w3.org/ns/oa#>
  PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
  SELECT ?field ?start ?end ?text WHERE {
    ?annotation oa:hasBody [ rdf:subject <decision> ; rdf:predicate ?field ; rdf:object ?text ] ;
                oa:hasTarget/oa:hasSelector [ oa:start ?start ; oa:end ?end ] .
  } ORDER BY ?start
  ```

## Configuration

Settings are in `config/config.json`, validated at startup via Pydantic: invalid values cause a startup failure with a
descriptive error. Secrets go in environment variables, with `__` as the nested delimiter (e.g.
`SEGMENTATION__LLM__API_KEY`), set in `docker-compose.override.yml`; never commit them to `config/config.json`.

### `segmentation.llm`

| Key | Default | Effect |
|---|---|---|
| `provider` | `ollama` | LangChain provider name: `mistralai`, `ollama` (the providers whose packages are in `requirements.txt`) |
| `model_name` | `mistral-nemo` | Model identifier as understood by the provider |
| `api_key` | `null` | API key, required for remote providers; set it via `SEGMENTATION__LLM__API_KEY` |
| `base_url` | `null` | Custom endpoint, required for Ollama and self-hosted models |
| `temperature` | `0.0` | Lower = more deterministic segmentation |
| `max_retries` | `3` | Attempts per LLM call on failure |
| `retry_delay` | `15.0` | Seconds between retries |

### `segmentation.targets`

Two targets, `lpdc-instance` for decisions and `lpdc-source-document` for uploaded source documents: which resources
they apply to, where their text is, and the shape and worked example for the prompt. An input gets the first target,
in this order, whose `target_filter` matches it. Both use the same shape and worked example.

```json
"targets": {
  "lpdc-instance": {
    "uri": "http://lblod.data.gift/id/shape-ner/configs/lpdc-instance",
    "label": "LPDC public service instance fields in a decision",
    "prefixes": "PREFIX besluit: <http://data.vlaanderen.be/ns/besluit#>",
    "target_filter": "{ ?target a besluit:Besluit . } UNION { ?target a besluit:Artikel . }",
    "text_predicate": "http://www.w3.org/ns/prov#value",
    "shape_path": "/config/shapes/instantie-shape.ttl",
    "example_text_path": "/config/examples/lpdc-lievegem-example.txt",
    "example_answer_path": "/config/examples/lpdc-lievegem-example.json",
    "placeholders": true
  }
}
```

Relative paths are resolved against the project root. The shapes and examples are in `config/shapes/` and `config/examples/`, mounted at `/config/shapes` and `/config/examples` (see `docker-compose.yaml`), so the configured paths are absolute.

| Key | Effect |
|---|---|
| `uri` | URI identifying the target, e.g. for a test case to name it (`test:config`) |
| `label` | Human-readable name of the target |
| `prefixes` | `PREFIX` declarations used by `target_filter` |
| `target_filter` | SPARQL graph pattern on `?target`, the resource in the input container: it is processed with this target when it matches, e.g. a `besluit:Besluit` or `besluit:Artikel`. It runs without `GRAPH`, so it matches in any graph |
| `shape_path` | The LPDC instance shape (Turtle), all its node shapes |
| `example_text_path` | Text of the worked example, a Lievegem decision, shown numbered in the prompt together with the answer in `example_answer_path`. Leave it out for no worked example |
| `example_answer_path` | The expected JSON answer for the text in `example_text_path`, with the structure and property keys of the prompt: they change with the shape |
| `text_predicate` | Property of the input holding its text (`prov:value`, `lpdc:extractedHtml`), in any graph |
| `placeholders` | `true`: a relation to a code list concept or an organisation (e.g. the target audience, the competent authority) is given as the passage that mentions it, which is the candidate span for the relation. With `false`, the prompt says to leave such relations out. Default `false` |

## Tests

```bash
docker compose exec shape-ner-service sh -c 'cd /app && uv run --with pytest pytest'
```

The segmentation test cases replay recorded LLM answers, so they need neither the LLM nor the triplestore. To add a
case, see [tests/cases/README.md](tests/cases/README.md).

## Deployment

- **Network**: ensure the `app-lpdc-digitaal-loket_default` network exists, or update the network name in
  `docker-compose.yaml`.
- **Ports**: the service runs on port 80 internally. For production, expose it via the dispatcher instead of opening
  ports directly.
- **Volumes**: the `config/` folder (`config.json`, `shapes/` and `examples/`) is mounted read-only at `/config`.
