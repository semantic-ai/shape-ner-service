# Shape-ner-service for LPDC

Finds the passages in an OSLO decision (`besluit:Besluit` or `besluit:Artikel`) or an uploaded LPDC source document
(`lpdc:SourceDocument`) that are candidates for the fields of an LPDC public service instance
([instantie shape](config/shapes/instantie-shape.ttl), all fields), and annotates them on the decision or document.
The LPDC frontend highlights them, and the user decides whether to copy a passage into a field: the service itself
creates no instance or other resource.

## What it does

For each input, an LLM finds the instance and the items the instance shape describes (e.g. its costs, its
requirements) and the values of their properties. The service then:

- locates every value verbatim in the text, as exact character offsets into the literal;
- turns the answer into a candidate instance in memory and validates it against the shape. A passage it cannot locate
  and a shape violation are both problems: the LLM gets them and tries again, at most three attempts in all, and the
  answer with the fewest problems is used. The candidate instance is only used for this validation and is never
  stored: only the annotations are. A field can have several candidate passages, so the minimum and maximum counts
  and one value per language (`sh:uniqueLang`) are not checked;
- annotates each candidate span on the input (see [Output](#output)).

The input itself is never changed. An input that already has annotations of this service in the AI graph is passed
forward without asking the LLM again; to process it again, delete those annotations.

The task is `SpanExtractionTask` in [src/task/span_extraction.py](src/task/span_extraction.py); its segmentor is
`LLMSegmentorWithShape` in [src/library/segmentors.py](src/library/segmentors.py).

## Input

A scheduled task with an input container. These are the triples the service reads, in its `JOB_GRAPH` and
`DATA_CONTAINER_GRAPH`:

```sparql
PREFIX task: <http://redpencil.data.gift/vocabularies/tasks/>
PREFIX adms: <http://www.w3.org/ns/adms#>
PREFIX dct: <http://purl.org/dc/terms/>
PREFIX nfo: <http://www.semanticdesktop.org/ontologies/2007/03/22/nfo#>

INSERT DATA {
  GRAPH <JOB_GRAPH> {
    <task> a task:Task ;
        dct:isPartOf <job> ;
        adms:status <http://redpencil.data.gift/id/concept/JobStatus/scheduled> ;
        task:operation <http://lblod.data.gift/id/jobs/concept/TaskOperation/lpdc-spans> ;
        task:inputContainer <container> .
  }
  GRAPH <DATA_CONTAINER_GRAPH> {
    <container> a nfo:DataContainer ;
        task:hasResource <decision or source document> .   # one triple per input; several are allowed
  }
}
```

The rest (the `cogs:Job` itself, `mu:uuid`s, `dct:created`, the job's status and operation, `task:index`) is
convention. `dct:isPartOf` is needed for the service to fail the task if it restarts while the task is busy. The service picks the task up when the delta-notifier calls
`POST /delta`, and at startup. It never changes the job: the job's creator sets its status.

The text of each input:

- a decision (`besluit:Besluit` or `besluit:Artikel`): its `prov:value`, the operative part of the decision with the
  text of its articles. The motivation (`besluit:motivering`) is not in it;
- an uploaded source document (`lpdc:SourceDocument`): its `lpdc:extractedHtml`, the HTML that
  lpdc-document-to-html-service made of the uploaded file, one block element per line.

An input that is neither, or has no text, is skipped. If no matched input has text, the task fails.

A decision has one `prov:value` (besluit-publicatie). If it has several anyway, each is segmented and annotated with
offsets into that value. A passage that several values have at the same offsets is annotated once.

## Output

One `oa:Annotation` per candidate span, written to the AI graph (`AI_GRAPH`) with a subclass of
`RelationExtractionAnnotation` of decide-ai-service-base that adds `ext:propertyPathForText`:

```turtle
<annotation> a oa:Annotation ;
    oa:motivatedBy oa:linking ;
    oa:hasBody <statement> ;
    oa:hasTarget <target> .
<statement> a rdf:Statement ;
    rdf:subject <input> ;
    rdf:predicate m8g:hasCost ;                         # the field the span is a candidate for
    rdf:object "De retributie bedraagt 10 euro ..." .   # the span text
<target> a oa:SpecificResource ;
    oa:hasSource <input> ;                              # the decision or source document holding the span
    ext:propertyPathForText prov:value ;                # the property of the input whose text holds the span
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

The offsets refer to the literal named by `ext:propertyPathForText`. In the HTML they are offsets into the markup, so a
span over several paragraphs includes their tags.

The annotations of this service on an input (bind `?task` to keep one run). The agent is in `JOB_GRAPH` and the
annotations in `AI_GRAPH`, so the query has no `GRAPH` clause:

```sparql
PREFIX oa: <http://www.w3.org/ns/oa#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX prov: <http://www.w3.org/ns/prov#>
PREFIX ext: <http://mu.semte.ch/vocabularies/ext/>

SELECT ?field ?text ?textProperty ?start ?end WHERE {
  ?annotation oa:hasBody [ rdf:subject <input> ; rdf:predicate ?field ; rdf:object ?text ] ;
      oa:hasTarget [ ext:propertyPathForText ?textProperty ; oa:hasSelector [ oa:start ?start ; oa:end ?end ] ] .
  ?task prov:generated ?annotation ;
      prov:wasAssociatedWith ?agent .
  ?agent prov:specializationOf <http://lblod.data.gift/id/components/span-extraction/v1.0.0> .
} ORDER BY ?start ?end
```

The task also records its outcome:

- **Status** (`JOB_GRAPH`): `adms:status` goes from `scheduled` to `busy` to `success` or `failed`. With the final
  status it gets `ext:startedAt` and `ext:endedAt`.
- **Results containers**: one `task:resultsContainer` (in `JOB_GRAPH`) per processed or already annotated input, a
  `nfo:DataContainer` in `DATA_CONTAINER_GRAPH` whose `task:hasResource` is that input. A failed task keeps those of
  the inputs it finished. A task whose inputs no target matches succeeds without any.
- **Errors**: a failed task also gets a results container holding an `ext:ErrorMessage` with the error in
  `dct:description` (link, container and message all in `DATA_CONTAINER_GRAPH`).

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

The service listens on host port 8086 (see `docker-compose.yaml`).

## API endpoints

- `POST /delta` - Receive delta notifications for task processing
- `GET /task/operations` - List available task operations
- `POST /test/job` - **Development only** (`MODE=development`). Inserts a busy job with one scheduled `lpdc-spans`
  task, whose input container holds the given decisions or source documents. Body: `target_nodes`, their URIs:
  ```bash
  curl -X POST localhost:8086/test/job -H 'Content-Type: application/json' \
    -d '{"target_nodes": ["http://data.lblod.info/id/besluiten/<uuid>"]}'
  ```
  They and their text must be in the triplestore. Follow the task and find the annotations as in [Output](#output).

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
