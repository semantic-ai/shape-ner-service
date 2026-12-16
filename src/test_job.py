"""
Development-only endpoint to insert a span extraction test job.

Inserts a busy job with one scheduled span extraction task, whose input container holds the given decisions. The
delta-notifier then calls /delta, which processes it.
"""
import uuid
from datetime import datetime, timezone
from string import Template

from flask import Blueprint, request
from pydantic import BaseModel, Field, ValidationError

from helpers import update, logger
from escape_helpers import sparql_escape_uri, sparql_escape_string, sparql_escape_datetime
from decide_ai_service_base.sparql_config import get_prefixes_for_query, GRAPHS, JOB_STATUSES

from .task.span_extraction import SPAN_EXTRACTION_OPERATION

SPAN_EXTRACTION_JOB_OPERATION = "http://lblod.data.gift/id/jobs/concept/JobOperation/lpdc-spans"
TEST_JOB_CREATOR = "http://lblod.data.gift/services/shape-ner-service"

JOB_BASE = "http://redpencil.data.gift/id/job/"
TASK_BASE = "http://redpencil.data.gift/id/task/"
DATA_CONTAINER_BASE = "http://redpencil.data.gift/id/dataContainers/"


class TestJobRequest(BaseModel):
    """The decisions (besluit:Besluit or besluit:Artikel URIs) to extract the candidate spans of."""
    target_nodes: list[str] = Field(min_length=1)


class TestJobResponse(BaseModel):
    job: str
    task: str


blueprint = Blueprint("test_job", __name__)


@blueprint.route("/test/job", methods=["POST"])
def create_test_job():
    try:
        body = TestJobRequest.model_validate(request.get_json(silent=True))
    except ValidationError as e:
        return {"detail": e.errors()}, 422

    job_id, task_id, container_id = (str(uuid.uuid4()) for _ in range(3))
    job_uri = JOB_BASE + job_id
    task_uri = TASK_BASE + task_id
    container_uri = DATA_CONTAINER_BASE + container_id
    now = sparql_escape_datetime(datetime.now(timezone.utc))
    resources = "".join(f"\n                task:hasResource {sparql_escape_uri(node)} ;" for node in body.target_nodes)

    q = Template(
        get_prefixes_for_query("task", "adms", "dct", "mu", "nfo") +
        """
        PREFIX cogs: <http://vocab.deri.ie/cogs#>
        INSERT DATA {
          GRAPH $jobs_graph {
            $job a cogs:Job ;
                mu:uuid $job_id ;
                dct:created $now ;
                dct:modified $now ;
                dct:creator $creator ;
                adms:status $busy ;
                task:operation $job_operation .

            $task a task:Task ;
                mu:uuid $task_id ;
                dct:created $now ;
                dct:modified $now ;
                dct:isPartOf $job ;
                adms:status $scheduled ;
                task:operation $task_operation ;
                task:index "0" ;
                task:inputContainer $container .
          }
          GRAPH $containers_graph {
            $container a nfo:DataContainer ;$resources
                mu:uuid $container_id .
          }
        }
        """
    ).substitute(
        jobs_graph=sparql_escape_uri(GRAPHS["jobs"]),
        containers_graph=sparql_escape_uri(GRAPHS["data_containers"]),
        job=sparql_escape_uri(job_uri),
        job_id=sparql_escape_string(job_id),
        now=now,
        creator=sparql_escape_uri(TEST_JOB_CREATOR),
        busy=sparql_escape_uri(JOB_STATUSES["busy"]),
        job_operation=sparql_escape_uri(SPAN_EXTRACTION_JOB_OPERATION),
        task=sparql_escape_uri(task_uri),
        task_id=sparql_escape_string(task_id),
        scheduled=sparql_escape_uri(JOB_STATUSES["scheduled"]),
        task_operation=sparql_escape_uri(SPAN_EXTRACTION_OPERATION),
        container=sparql_escape_uri(container_uri),
        container_id=sparql_escape_string(container_id),
        resources=resources,
    )

    update(q, sudo=True)
    logger.info(f"Inserted test job {job_uri} with task {task_uri}")
    return TestJobResponse(job=job_uri, task=task_uri).model_dump(), 201
