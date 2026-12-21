# Entity extraction service

Extracts the entities in texts, as described by SHACL node shapes. Which inputs it handles, and along which node
shapes, is configured per use case as a target (see [Configuration](#configuration)); the configured target segments
decision expressions into a decision and its articles.

For each input of a `shape-ner` task that a target applies to, an LLM finds the structures the target's node shapes
describe and the values of their properties. The service then:

- locates every value verbatim in the text;
- validates the result against the shapes, and asks the LLM again with the violations, up to three times;
- writes every entity it finds (e.g. a decision and its articles) to the AI graph as a new entity, with a new URI;
- links each new entity to the input with an `oa:Annotation` (`oa:motivatedBy oa:tagging`): the entity as
  `oa:hasBody`, and as `oa:hasTarget` the input with a `oa:TextPositionSelector` of where in its text the entity was
  found. The task's `prov:Activity` generated it, associated with this service's component.

The input itself is never changed. New entities can refer to existing entities related to the input (see
`related_entities`), which are never changed either.

Linking the entities to the same entities already in the triplestore (e.g. a decision harvested from another
publication) is left to a separate reconciliation service.

The task is `EntityExtractionTask` in [src/task/entity_extraction.py](src/task/entity_extraction.py); its
segmentor is `LLMSegmentorWithShape` in [src/library/segmentors.py](src/library/segmentors.py).

## Requirements

- Docker and Docker Compose
- The app-decide stack (triplestore, delta-notifier, job-controller, annotation-job-splitter), whose Docker network
  `app-decide_default` the service joins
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
- `POST /extract` - Extract entities from text interactively, without writing to the triplestore. Body:
  ```json
  {
    "text": "1. Een besluit.",
    "target": "entities",
    "shape": "<optional SHACL Turtle>",
    "nodeShapes": ["<optional node shape URI>"],
    "relatedEntities": ["<optional existing entity URI>"],
    "context": [
      {"uri": "http://example.org/id/behandeling/1",
       "shape": "https://data.vlaanderen.be/shacl/besluit-publicatie#BehandelingVanAgendapuntShape"}
    ]
  }
  ```
  `text` is required. `target` is an optional name from `segmentation.targets` (defaulting to the first target) and
  selects that target's shape, node shapes and settings; the app's entity discovery sends `target: "entities"`, which
  selects the person, mandataris, mandaat, organisation and IPDC-LPDC instance shapes and finds them in any kind of
  text.
  `shape` optionally overrides the target's shape file with SHACL Turtle, and `nodeShapes` optionally selects node
  shapes from it (empty for all node shapes in the shape). `relatedEntities` optionally lists existing entities the
  text relates to by URI; their types and labels are read from the triplestore so new entities can refer to them, but
  they are never changed. `context` optionally lists existing entities outside the text (e.g. the frontend-owned
  behandeling and its besluit): each entry has a `uri` and optionally a `shape` node shape URI (or SHACL Turtle), a
  `shapeTurtle` defining the node shape when it is not in the shape graph, a `label`, or a `type`. Their shapes
  provide the relations from the context entity to discovered entities; they are not structures to discover in the
  text and are never treated as complete SHACL instances by validation. The text itself is not treated as an
  implicit root entity: entities and relations come only from occurrences of the selected shapes in the text. The
  response holds the entities found, in document order, and the Turtle of the proposed additions:
  ```json
  {
    "entities": [
      {
        "id": "N1",
        "uri": "http://data.example.com/id/besluit/1",
        "start": 0,
        "end": 15,
        "type": "http://data.vlaanderen.be/ns/besluit#Besluit",
        "typeLabel": "Besluit",
        "entityText": "1. Een besluit.",
        "relations": [
          {"predicate": "http://data.europa.eu/eli/ontology#has_part",
           "object": {"entityId": "N2"}},
          {"predicate": "http://data.vlaanderen.be/ns/besluit#isGehoudenDoor",
           "object": {"uri": "http://example.org/id/org/1", "start": 16, "end": 30,
                      "entityText": "de Gemeenteraad"}}
        ]
      }
    ],
    "turtle": "<proposed new entities and relations from context entities>"
  }
  ```
  `start` and `end` are UTF-16 code unit offsets into the submitted `text` (matching JavaScript strings), `uri` is
  the proposed URI of the entity, `type` is the entity's RDF class (the shape's `sh:targetClass`, or a relation's
  `sh:class` for a placeholder), `typeLabel` is the shape's name (its `sh:name`, `rdfs:label` or the local name of
  the class) and `entityText` is the text at that span. `relations` holds the entity's relation properties from the
  shape: `object.entityId` refers to another extracted entity by its `id`, while `object.uri` (with the mention's
  offsets and text when the LLM gave them) refers to an existing related entity. `turtle` contains the proposed
  triples for the new entities and the relations from context entities (e.g. behandeling → besluit `prov:generated`
  and behandeling → mandataris `besluit:heeftVoorzitter`/`heeftSecretaris`/`heeftAanwezige`), without duplicating
  triples already present for the context entities. Pass the text content of an HTML document (not its markup); the
  frontend is responsible for turning the offsets into RDFa.
- `POST /test/job` - **Development only** (`MODE=development`). Inserts a `shape-ner` job with a SHACL target shape and a scheduled `singleton-job` task, so the job-controller and annotation-job-splitter create the `shape-ner` tasks. Body: either `target_nodes` (expression URIs), or `target_class` together with `target_graph`:
  ```bash
  curl -X POST localhost:8086/test/job -H 'Content-Type: application/json' \
    -d '{"target_nodes": ["http://data.lblod.info/id/expressions/<uuid>"]}'
  ```

An input that already has annotations of this service in the AI graph is passed forward without segmenting it again;
to segment it again, delete those annotations.

## Configuration

Settings are in `config/config.json`, validated at startup via Pydantic: invalid values cause a startup failure with a
descriptive error. Secrets go in environment variables, with `__` as the nested delimiter (e.g.
`SEGMENTATION__LLM__API_KEY`), set in `docker-compose.override.yml`; never commit them to `config/config.json`.

Interactive `POST /extract` responses are cached in an in-process LRU cache keyed by the exact request data (`text`,
`target`, `shape`, `nodeShapes`, `relatedEntities` and `context`), so an identical request does not call the LLM
again. The cache holds 20 responses by default; set `EXTRACTION_CACHE_SIZE` to change its size (`0` disables it).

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

The use cases, by name, after the targets of the
[annotation-review-service](https://github.com/lblod/annotation-review-service/blob/master/config/config.ts). For each
resource in a task's input container, the service tries the targets in order: the first whose `target_filter`
matches the resource decides how it is segmented. A resource no target matches is skipped.

```json
"targets": {
  "uittreksel": {
    "label": "Uittreksel van besluit",
    "prefixes": "PREFIX eli: <http://data.europa.eu/eli/ontology#>",
    "target_filter": "?target a eli:Expression .",
    "text_predicate": "https://data.europarl.europa.eu/def/epvoc#expressionContent",
    "shape_path": "/config/shapes/notulen-shape.ttl",
    "node_shapes": ["https://data.vlaanderen.be/shacl/besluit-publicatie#BesluitShape", "..."],
    ...
  }
}
```

Relative paths are resolved against the project root. The shapes and examples are in `config/shapes/` and `config/examples/`, mounted at `/config/shapes` and `/config/examples` (see `docker-compose.yaml`), so the configured paths are absolute.

| Key | Effect |
|---|---|
| `uri` | URI identifying the target, e.g. for a test case to name it (`test:config`) |
| `label` | Human-readable name of the target |
| `prefixes` | `PREFIX` declarations used by `target_filter` and `related_entities` |
| `target_filter` | SPARQL graph pattern on `?target`, the resource; the target applies when it matches. It runs without `GRAPH`, so it matches in any graph |
| `related_entities` | SPARQL graph pattern binding `?entity` from `?target`: existing entities related to the resource (e.g. the session of a decision). They are listed in the prompt, and the new entities can refer to them through a relation, when they are an instance of the class the relation needs. They are never changed. Leave it out for none |
| `shape_path` | SHACL shape (Turtle) describing what to segment |
| `node_shapes` | Node shapes of the shape to segment; empty for all |
| `html_example_path` | Example HTML document whose element ids match the shape's usage notes; it gives the examples in the prompt. Leave it out for no examples |
| `ontologies` | Vocabularies whose `rdfs:subClassOf` hierarchy decides which classes an entity is an instance of, e.g. whether an existing entity fits a relation |
| `usage_note_predicate` | Property of the shape's node and property shapes holding the id of their example element; without it, there are no examples |
| `text_predicate` | Property of the resource holding the text to segment, in any graph |
| `numbered_parts` | `true` when the occurrences of a structure are numbered, with numbered sub-parts (`Artikel 1.1` under `Artikel 1`). The prompt then tells the LLM that a sub-part belongs to its part, and when the LLM returns a sub-part, or an occurrence without a number after a numbered one, anyway, it is merged into the occurrence before it. Default `false` |
| `require_relations` | `true` when every new entity that another returned entity could refer to through a relation must be referred to by one (e.g. an article of a decision). Set `false` for targets that find standalone entities such as persons and organisations in any text. Default `true` |
| `prompt_rules` | Rules on how the target's documents are divided, added to the prompt's rules on spans. The `uittreksel` target has one: an occurrence is never split at a heading |
| `placeholders` | `true` to let a relation to a class that no node shape in scope is of (e.g. the minutes of a session, a `foaf:Document`) be given as the passage that mentions what it refers to. That passage becomes a new entity of the relation's `sh:class`, one per distinct passage, with no properties of its own, annotated on the input like the other entities. Default `false` |

## Tests

```bash
docker compose exec shape-ner-service sh -c 'cd /app && uv run --with pytest pytest'
```

The segmentation test cases replay recorded LLM answers, so they need neither the LLM nor the triplestore. To add a
case, see [tests/cases/README.md](tests/cases/README.md).

## Deployment

- **Network**: ensure the `app-decide_default` network exists, or update the network name in `docker-compose.yaml`.
- **Ports**: the service runs on port 80 internally. For production, expose it via the dispatcher instead of opening
  ports directly.
- **Volumes**: the `config/` folder (`config.json`, `shapes/` and `examples/`) is mounted read-only at `/config`.
