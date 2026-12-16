import os
from threading import Lock, Thread
from types import SimpleNamespace
from helpers import logger

# TODO: remove once decide_ai_service_base uses Flask.
app.state = SimpleNamespace()

from src.airo import register_airo
from src.task import SpanExtractionTask, SPAN_COMPONENT
from decide_ai_service_base.util import fail_busy_and_scheduled_tasks, TaskProcessor, wait_for_triplestore, process_open_tasks, write_agent_info

from decide_ai_service_base.schema import NotificationResponse, TaskOperationsResponse
from decide_ai_service_base.task import Task

if os.environ.get("MODE") == "development":
    from src.test_job import blueprint as test_job_blueprint
    app.register_blueprint(test_job_blueprint)


_open_tasks_lock = Lock()


logger.info("Startup running in PID %s", os.getpid())
wait_for_triplestore()
write_agent_info("http://lblod.data.gift/id/components/shape-ner/v1.0.0", SPAN_COMPONENT)

fail_busy_and_scheduled_tasks()
register_airo()
Thread(target=process_open_tasks, args=(_open_tasks_lock,), daemon=True).start()


@app.route("/delta", methods=["POST"])
def delta():
    Thread(target=TaskProcessor(_open_tasks_lock), daemon=True).start()
    return NotificationResponse(status="accepted", message="Processing started").model_dump(), 202


@app.route("/task/operations", methods=["GET"])
def get_task_operations():
    return TaskOperationsResponse(
        task_operations=[
            clz.__task_type__ for clz in Task.supported_operations()
        ]
    ).model_dump()
