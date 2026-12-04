# Segmentation test cases

Each folder here is one test case for `tests/test_segmentation_cases.py`. A case is one text with the segmentation we
expect for it. A normal `pytest` run replays the LLM answers recorded for each case, so it needs neither the LLM nor the
triplestore. The file formats are described in the docstring of `tests/support.py`.

A folder is a case when it holds an `input.ttl`. You write these files by hand:

| File           | Required | Contents                                                                            |
|----------------|----------|-------------------------------------------------------------------------------------|
| `input.ttl`    | yes      | the resource to segment, with its text                                              |
| `patterns.ttl` | yes      | what the output must contain                                                        |
| `README.md`    | no       | title, description and source of the case (only for people, the tests don't read it) |

Recording the case writes `prompts/`, `answers.json` and `output.ttl`. Every run writes `out/`, which is not in git.

## Adding a case

### 1. Create the folder

Name it `SEGTC<number>-<short-name>`, with the next free number, e.g. `tests/cases/SEGTC0004-gent-subsidie-lpdc`.

### 2. Write `input.ttl`

`input.ttl` holds exactly one resource with the text to segment. The text goes under the `text_predicate` of the
case's target (see `test:config` in step 3; for the `lpdc-instance` target in `config/config.json`,
`prov:value`).
Zero or several such resources make the case fail to load.

The resource also needs what the target's `target_filter` checks, e.g. `a besluit:Besluit` for `lpdc-instance`. The
resource itself is never changed: every entity found in its text is new.

```turtle
@prefix besluit: <http://data.vlaanderen.be/ns/besluit#> .
@prefix prov: <http://www.w3.org/ns/prov#> .

<http://data.lblod.info/id/besluiten/...> a besluit:Besluit ;
    prov:value """
...the full text...
""" .
```

The quickest way to get real data is to query the triplestore of a running stack (e.g. in its SPARQL endpoint) and
paste the result as Turtle:

```sparql
CONSTRUCT { ?s ?p ?o } WHERE {
  VALUES ?s { <http://data.lblod.info/id/besluiten/...> }
  GRAPH ?g { ?s ?p ?o }
}
```

### 3. Write `patterns.ttl`

`patterns.ttl` has one `test:Case` node with the case's target and counts. Every other triple in it is a
pattern the output must match:

```turtle
@prefix test: <http://example.org/segmentation-test#> .
@prefix lpdcExt: <https://productencatalogus.data.vlaanderen.be/ns/ipdc-lpdc#> .
@prefix m8g: <http://data.europa.eu/m8g/> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .

[] a test:Case ;
    test:config <http://lblod.data.gift/id/shape-ner/configs/lpdc-instance> ;  # a config uri (see config.json)
    test:count [ test:class lpdcExt:InstancePublicServiceSnapshot ; test:number 1 ] .

# The membership fees are a cost
[] a rdf:Statement ;
    rdf:predicate m8g:hasCost ;
    rdf:object "12 euro"^^test:contains .
```

- **URIs** must be in the output exactly as written.
- **Blank nodes** match any entity, since the URIs of new entities are minted per run.
- **Literals** are compared on their text, ignoring whitespace and language tags. `^^test:startsWith` and
  `^^test:contains` match part of the text.

To check that something is *not* in the output, add a `test:absent` to the `test:Case` node: a blank node with a
pattern, written the same way, that the output must not match. `[]` as an object matches any value:

```turtle
[] a test:Case ;
    test:absent [ a rdf:Statement ; rdf:predicate lpdcExt:exception ; rdf:object [] ] .   # no exception
```

Keep the patterns to what matters for the case: the general checks in `test_segmentation_cases.py` already cover what
holds for every segmentation. `SEGTC0003-puurs-bibliotheek-retributie-lpdc/patterns.ttl` is a complete example.

### 4. Write `README.md`

Describe what the case is about and where the text comes from. Copy the layout of `SEGTC0003-puurs-bibliotheek-retributie-lpdc/README.md`.

### 5. Record the case

Recording calls the LLM, so it needs the API key of the configured provider. Run it in the service container:

```sh
docker compose exec shape-ner-service sh -c 'cd /app && SEGMENTATION_RECORD=1 uv run --with pytest pytest tests/test_segmentation_cases.py -k SEGTC0004'
```

This writes `prompts/`, `answers.json` and `output.ttl`, and checks the patterns. If a pattern fails, look at
`out/segments.ttl`. If the pattern is wrong, fix it and replay (step 6); there's no need to record again. If the
segmentation is wrong, that's the bug the case is for.

Until a case is recorded, a normal run skips it ("has not been recorded yet").

### 6. Check the replay and commit

```sh
pytest tests/test_segmentation_cases.py -k SEGTC0004
```

Review `prompts/`, `answers.json` and `output.ttl`, then commit the folder (without `out/`).

## Keeping cases up to date

- **A change alters the prompts** (shape, worked example, prompt text): the replay fails on the prompt snapshot. Record the
  affected cases again with `SEGMENTATION_RECORD=1` and review the diff.
- **A change alters only the output**, not the prompts: rewrite `output.ttl` from the recorded answers, without the
  LLM, with `SEGMENTATION_RECORD=output`.
