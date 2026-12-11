# Demo

A Streamlit app to try the service on decisions: pick a municipality and one of its decisions, start a task, and see
the candidate LPDC fields highlighted in the decision's text. Hover a highlight to see its fields. Uploaded source
documents are not listed.

## Run

Requires Docker with Docker Compose; nothing else to install.

1. Run the LPDC stack (app-lpdc-digitaal-loket) locally, with decisions in its triplestore. It creates the Docker
   network `app-lpdc-digitaal-loket_default` that the demo joins.
2. Put the LLM API key in `docker-compose.override.yml` (see the [README](../README.md#quick-start)).
3. From the root of this repository, start the service and the demo:
   ```bash
   docker compose -f docker-compose.yaml -f docker-compose.override.yml -f demo/docker-compose.yml up --build
   ```
4. Open http://localhost:8501.

## Use

1. Choose a municipality, then one of its decisions.
2. Click "Find LPDC fields" and wait for the task to finish.
3. Hover a highlight to see the fields it is a candidate for.

The annotations go to their own graph, `http://mu.semte.ch/graphs/shape-ner-test`. A decision that was processed
before is not processed again: click "Delete its annotations" first.
