"""DBOS context reference pass-throughs on ``Durable``."""

from __future__ import annotations

import asyncio
import inspect
import logging
from typing import Any

from dbos import (
    DBOS,
    ExternalObjectRef,
    ExternalStore,
    Queue,
    SendMessage,
    StepReservation,
    VersionInfo,
    WorkflowHandle,
    WorkflowHandleAsync,
    WorkflowSchedule,
    WorkflowSerializationFormat,
    WorkflowStatus,
)

from dspy_agent_tools import Durable

from .conftest import unique_name


def test_context_variables_auth_and_context_managers():
    assert Durable.workflow_id is None
    assert Durable.step_id is None
    assert Durable.step_status is None
    assert Durable.shard_key is None
    assert isinstance(Durable.application_version, str)
    assert isinstance(Durable.executor_id, str)
    assert isinstance(Durable.logger, logging.Logger)
    assert Durable.tracer is not None
    assert inspect.isclass(Durable.StepStatus)
    assert Durable.WorkflowStatus is WorkflowStatus
    assert Durable.ExternalObjectRef is ExternalObjectRef
    assert Durable.ExternalStore is ExternalStore
    assert Durable.WorkflowSerializationFormat is WorkflowSerializationFormat
    assert Durable.SendMessage is SendMessage
    assert Durable.StepReservation is StepReservation
    assert Durable.WorkflowHandle is WorkflowHandle
    assert Durable.WorkflowHandleAsync is WorkflowHandleAsync
    assert Durable.WorkflowSchedule is WorkflowSchedule
    assert Durable.VersionInfo is VersionInfo
    assert inspect.isclass(Durable.SetWorkflowID)
    assert inspect.isclass(Durable.SetShardKey)
    assert inspect.isclass(Durable.SetWorkflowTimeout)
    assert inspect.isclass(Durable.SetWorkflowAttributes)
    assert inspect.isclass(Durable.PropagateOtelContext)
    assert inspect.isclass(Durable.DBOSContextEnsure)
    assert inspect.isclass(Durable.DBOSContextSetAuth)

    @Durable.workflow(name=unique_name("ctx-vars"))
    def context_vars() -> dict[str, Any]:
        with Durable.DBOSContextSetAuth("alice", ["admin"]):
            first = (
                Durable.authenticated_user,
                Durable.authenticated_roles,
                Durable.assumed_role,
            )
        Durable.set_authentication("bob", ["reader"])
        second = (
            Durable.authenticated_user,
            Durable.authenticated_roles,
            Durable.assumed_role,
        )

        def inner() -> tuple[int | None, Any]:
            return Durable.step_id, Durable.step_status

        step_id, step_status = Durable.run_step(None, inner)
        reservation: StepReservation = Durable.reserve_step()
        reserved = reservation.run(None, lambda: 99)
        return {
            "workflow_id": Durable.workflow_id,
            "step_id": Durable.step_id,
            "step_status": Durable.step_status,
            "shard_key": Durable.shard_key,
            "span": Durable.span,
            "first_auth": first,
            "second_auth": second,
            "step": (step_id, step_status),
            "reserved": reserved,
        }

    run = context_vars.start()
    result = run.result()
    assert result["workflow_id"] == run.id
    assert result["step_id"] is None
    assert result["step_status"] is None
    assert result["shard_key"] is None
    assert result["span"] is None or hasattr(result["span"], "set_attribute")
    assert result["first_auth"] == ("alice", ["admin"], None)
    assert result["second_auth"] == ("bob", ["reader"], None)
    step_id, step_status = result["step"]
    assert isinstance(step_id, int)
    assert isinstance(step_status, Durable.StepStatus)
    assert step_status.step_id == step_id
    assert result["reserved"] == 99

    @Durable.workflow(name=unique_name("ctx-options"))
    def option_workflow(value: int) -> int:
        return value + 1

    fixed_id = unique_name("ctx-workflow-id")
    with Durable.SetWorkflowID(fixed_id):
        handle: WorkflowHandle[int] = Durable.start_workflow(option_workflow, 4)
    assert handle.get_workflow_id() == fixed_id
    assert handle.get_result() == 5

    with Durable.SetWorkflowTimeout(30.0):
        timed = Durable.start_workflow(option_workflow, 5)
    assert timed.get_result() == 6

    marker = unique_name("attrs")
    with Durable.SetWorkflowAttributes({"batch": marker}):
        attributed = Durable.start_workflow(option_workflow, 6)
    assert attributed.get_result() == 7
    attributed_status = Durable.get_workflow_status(attributed.workflow_id)
    assert attributed_status is not None
    assert attributed_status.attributes == {"batch": marker}

    with Durable.PropagateOtelContext():
        otel_handle = Durable.start_workflow(option_workflow, 7)
    assert otel_handle.get_result() == 8
    with Durable.DBOSContextEnsure():
        assert Durable.workflow_id is None
    with Durable.SetShardKey("tenant-a"):
        pass


def test_context_methods_and_management_sync():
    @Durable.workflow(name=unique_name("ctx-sync"))
    def echo(value: int) -> int:
        return value

    @DBOS.workflow(name=unique_name("ctx-raw-sync"))
    def raw_sync(value: int) -> int:
        return value + 2

    raw_handle: WorkflowHandle[int] = Durable.start_workflow(raw_sync, 1)
    assert raw_handle.get_result() == 3

    handle: WorkflowHandle[int] = Durable.start_workflow(echo, 11)
    assert handle.get_result() == 11
    assert Durable.get_result(handle.workflow_id) == 11
    status: WorkflowStatus | None = Durable.get_workflow_status(handle.workflow_id)
    assert isinstance(status, WorkflowStatus)
    retrieved: WorkflowHandle[int] = Durable.retrieve_workflow(handle.workflow_id)
    assert retrieved.get_result() == 11
    assert Durable.run_step(None, lambda: 3) == 3
    Durable.sleep(0, suspend=False)

    first = Durable.start_workflow(echo, 1)
    second = Durable.start_workflow(echo, 2)
    winner = Durable.wait_first([first, second], polling_interval_sec=0.01)
    assert winner.get_result() in (1, 2)

    @Durable.workflow(name=unique_name("ctx-events"))
    def events_workflow() -> str:
        Durable.set_event("answer", 42)
        Durable.write_stream("notes", "a")
        Durable.write_stream("notes", "b")
        Durable.close_stream("notes")
        return "done"

    event_handle = Durable.start_workflow(events_workflow)
    assert event_handle.get_result() == "done"
    assert (
        Durable.get_event(event_handle.workflow_id, "answer", timeout_seconds=0) == 42
    )
    events = Durable.get_all_events(event_handle.workflow_id)
    assert isinstance(events, dict)
    assert events["answer"] == 42
    assert list(
        Durable.read_stream(
            event_handle.workflow_id,
            "notes",
            polling_interval_sec=0.01,
            timeout_seconds=1,
        )
    ) == ["a", "b"]
    assert (
        Durable.read_stream_offset(
            event_handle.workflow_id,
            "notes",
            1,
            polling_interval_sec=0.01,
            timeout_seconds=1,
        )
        == "b"
    )

    @Durable.workflow(name=unique_name("ctx-recv"))
    def recv_workflow() -> Any:
        return Durable.recv("topic", timeout_seconds=5)

    receiver = Durable.start_workflow(recv_workflow)
    Durable.send(receiver.workflow_id, "hello", "topic")
    assert receiver.get_result() == "hello"
    receiver_bulk = Durable.start_workflow(recv_workflow)
    Durable.send_bulk(
        [
            Durable.SendMessage(
                destination_id=receiver_bulk.workflow_id,
                message="bulk",
                topic="topic",
            )
        ]
    )
    assert receiver_bulk.get_result() == "bulk"

    patch_name = unique_name("patch")
    old_patch = unique_name("old-patch")

    @Durable.workflow(name=unique_name("ctx-patch"))
    def patch_workflow() -> tuple[bool, bool]:
        return Durable.patch(patch_name), Durable.deprecate_patch(old_patch)

    assert patch_workflow.start().result() == (True, True)

    queue_name = unique_name("ctx-queue")
    queue: Queue = Durable.register_queue(queue_name)
    assert queue.name == queue_name
    retrieved_queue = Durable.retrieve_queue(queue_name)
    assert retrieved_queue is not None and retrieved_queue.name == queue_name
    assert any(item.name == queue_name for item in Durable.list_queues())

    @Durable.workflow(name=unique_name("ctx-enqueue"))
    def queued(value: int) -> int:
        return value + 1

    enqueued: WorkflowHandle[int] = Durable.enqueue_workflow(queue_name, queued, 5)
    assert enqueued.get_result() == 6
    raw_enqueued: WorkflowHandle[int] = Durable.enqueue_workflow(
        queue_name, raw_sync, 2
    )
    assert raw_enqueued.get_result() == 4
    opted = Durable.enqueue_workflow_with_options(
        {"queue_name": queue_name, "workflow_name": queued._run_workflow_name},
        value=8,
    )
    assert opted.get_result() == 9
    opted_positional = Durable.enqueue_workflow_with_options(
        {"queue_name": queue_name, "workflow_name": queued._run_workflow_name},
        9,
    )
    assert opted_positional.get_result() == 10
    Durable.delete_queue(queue_name)
    assert Durable.retrieve_queue(queue_name) is None

    Durable.update_workflow_attributes(handle.workflow_id, {"env": "test"})
    updated = Durable.get_workflow_status(handle.workflow_id)
    assert updated is not None and updated.attributes == {"env": "test"}
    Durable.set_workflow_delay(handle.workflow_id, delay_seconds=0)

    @Durable.workflow(name=unique_name("ctx-stepped"))
    def stepped() -> int:
        return Durable.run_step(None, lambda: 7)

    stepped_handle = Durable.start_workflow(stepped)
    assert stepped_handle.get_result() == 7
    forked = Durable.fork_workflow(stepped_handle.workflow_id, 1)
    assert forked.get_result() == 7
    assert Durable.list_workflow_steps(stepped_handle.workflow_id)

    assert Durable.list_queued_workflows(limit=1) == [] or isinstance(
        Durable.list_queued_workflows(limit=1), list
    )
    assert isinstance(Durable.recover_workflows([]), list)
    assert any(
        row.workflow_id == handle.workflow_id for row in Durable.list_workflows()
    )

    assert callable(Durable.store_external_object)
    assert callable(Durable.store_external_object_async)
    assert callable(Durable.load_external_object)
    assert callable(Durable.load_external_object_async)

    Durable.delete_workflow(forked.workflow_id)
    Durable.delete_workflow(stepped_handle.workflow_id)
    Durable.delete_workflow(handle.workflow_id)
    assert Durable.get_workflow_status(handle.workflow_id) is None


def test_debouncer_sync_and_version_management():
    @Durable.workflow(name=unique_name("ctx-debounce"))
    def bounce(value: int) -> int:
        return value * 10

    debouncer = Durable.Debouncer.create(bounce)
    handle: WorkflowHandle[int] = debouncer.debounce(unique_name("key"), 0.01, 3)
    assert handle.get_result() == 30
    reflected = Durable.Debouncer.create(bounce, debounce_timeout_sec=1.0)
    assert reflected is not None
    assert debouncer.func_name == bounce._run_workflow_name

    raw_bounce_name = unique_name("ctx-raw-debounce")

    @DBOS.workflow(name=raw_bounce_name)
    def raw_bounce(value: int) -> int:
        return value + 5

    raw_debouncer = Durable.Debouncer.create(raw_bounce)
    raw_debounced = raw_debouncer.debounce(unique_name("raw-key"), 0.01, 1)
    assert raw_debounced.get_result() == 6
    assert raw_debouncer.func_name == raw_bounce_name

    versions = Durable.list_application_versions()
    assert isinstance(versions, list)
    assert all(isinstance(item, dict) for item in versions)
    latest = Durable.get_latest_application_version()
    assert isinstance(latest, dict) and "version_name" in latest
    Durable.set_latest_application_version(latest["version_name"])


async def test_context_methods_async():
    @Durable.workflow(name=unique_name("ctx-async"))
    async def async_workflow(value: int) -> dict[str, Any]:
        async def inner() -> int | None:
            return Durable.step_id

        step_id = await Durable.run_step_async(None, inner)
        reservation = Durable.reserve_step()
        reserved = await reservation.run_async(None, inner)
        patched = await Durable.patch_async(unique_name("async-patch"))
        deprecated = await Durable.deprecate_patch_async(unique_name("async-old"))
        await Durable.set_event_async("key", value)
        await Durable.write_stream_async("notes", value)
        await Durable.close_stream_async("notes")
        await Durable.sleep_async(0, suspend=False)
        done, pending = await Durable.asyncio_wait([asyncio.sleep(0)])
        return {
            "value": value,
            "step_id": step_id,
            "reserved": reserved,
            "patched": patched,
            "deprecated": deprecated,
            "done": len(done),
            "pending": len(pending),
            "workflow_id": Durable.workflow_id,
        }

    handle: WorkflowHandleAsync[dict[str, Any]] = await Durable.start_workflow_async(
        async_workflow, 5
    )
    result = await handle.get_result()
    assert result["value"] == 5
    assert isinstance(result["step_id"], int)
    assert isinstance(result["reserved"], int)
    assert result["patched"] is True
    assert result["deprecated"] is True
    assert result["done"] >= 1
    assert result["pending"] == 0
    assert result["workflow_id"] == handle.workflow_id

    assert (
        await Durable.get_event_async(handle.workflow_id, "key", timeout_seconds=0) == 5
    )
    events = await Durable.get_all_events_async(handle.workflow_id)
    assert events["key"] == 5
    assert [
        value
        async for value in Durable.read_stream_async(
            handle.workflow_id,
            "notes",
            polling_interval_sec=0.01,
            timeout_seconds=1,
        )
    ] == [5]
    assert (
        await Durable.read_stream_offset_async(
            handle.workflow_id,
            "notes",
            0,
            polling_interval_sec=0.01,
            timeout_seconds=1,
        )
        == 5
    )
    status: WorkflowStatus | None = await Durable.get_workflow_status_async(
        handle.workflow_id
    )
    assert isinstance(status, WorkflowStatus)
    retrieved = await Durable.retrieve_workflow_async(handle.workflow_id)
    assert await retrieved.get_result() == result
    assert await Durable.get_result_async(handle.workflow_id) == result
    first = await Durable.wait_first_async([handle], polling_interval_sec=0.01)
    assert first.workflow_id == handle.workflow_id

    @Durable.workflow(name=unique_name("ctx-async-recv"))
    async def async_recv() -> Any:
        return await Durable.recv_async("topic", timeout_seconds=5)

    receiver = await Durable.start_workflow_async(async_recv)
    await Durable.send_async(receiver.workflow_id, "hi", "topic")
    assert await receiver.get_result() == "hi"
    receiver_bulk = await Durable.start_workflow_async(async_recv)
    await Durable.send_bulk_async(
        [
            Durable.SendMessage(
                destination_id=receiver_bulk.workflow_id,
                message="bulk",
                topic="topic",
            )
        ]
    )
    assert await receiver_bulk.get_result() == "bulk"

    queue_name = unique_name("ctx-async-queue")
    queue: Queue = await Durable.register_queue_async(queue_name)
    assert queue.name == queue_name
    assert any(item.name == queue_name for item in await Durable.list_queues_async())
    retrieved_queue = await Durable.retrieve_queue_async(queue_name)
    assert retrieved_queue is not None and retrieved_queue.name == queue_name

    @Durable.workflow(name=unique_name("ctx-async-enqueue"))
    async def queued(value: int) -> int:
        return value * 2

    @DBOS.workflow(name=unique_name("ctx-raw-async"))
    async def raw_async(value: int) -> int:
        return value + 100

    enqueued: WorkflowHandleAsync[int] = await Durable.enqueue_workflow_async(
        queue_name, queued, 4
    )
    assert await enqueued.get_result() == 8
    raw_enqueued = await Durable.enqueue_workflow_async(queue_name, raw_async, 2)
    assert await raw_enqueued.get_result() == 102
    opted = await Durable.enqueue_workflow_with_options_async(
        {"queue_name": queue_name, "workflow_name": queued._run_workflow_name},
        value=6,
    )
    assert await opted.get_result() == 12
    opted_positional = await Durable.enqueue_workflow_with_options_async(
        {"queue_name": queue_name, "workflow_name": queued._run_workflow_name},
        6,
    )
    assert await opted_positional.get_result() == 12
    await Durable.delete_queue_async(queue_name)
    assert await Durable.retrieve_queue_async(queue_name) is None

    assert isinstance(await Durable.list_workflows_async(limit=2), list)
    assert isinstance(await Durable.list_queued_workflows_async(limit=2), list)
    assert isinstance(await Durable.list_workflow_steps_async(handle.workflow_id), list)
    await Durable.update_workflow_attributes_async(handle.workflow_id, {"async": "yes"})
    updated = await Durable.get_workflow_status_async(handle.workflow_id)
    assert updated is not None and updated.attributes == {"async": "yes"}
    await Durable.set_workflow_delay_async(handle.workflow_id, delay_seconds=0)

    versions = await Durable.list_application_versions_async()
    assert versions
    latest = await Durable.get_latest_application_version_async()
    assert "version_name" in latest
    await Durable.set_latest_application_version_async(latest["version_name"])
    forked = await Durable.fork_workflow_async(handle.workflow_id, 1)
    await Durable.delete_workflow_async(forked.workflow_id)
    assert isinstance(await Durable.recover_workflows_async([]), list)
    await Durable.delete_workflow_async(handle.workflow_id)
    assert await Durable.get_workflow_status_async(handle.workflow_id) is None

    raw_handle = await Durable.start_workflow_async(raw_async, 1)
    assert await raw_handle.get_result() == 101


async def test_debouncer_async():
    @Durable.workflow(name=unique_name("ctx-debounce-async"))
    async def bounce(value: int) -> int:
        return value * 10

    debouncer = Durable.Debouncer.create_async(bounce)
    handle: WorkflowHandleAsync[int] = await debouncer.debounce_async(
        unique_name("key"), 0.01, 4
    )
    assert await handle.get_result() == 40
    reflected = Durable.Debouncer.create_async(bounce, debounce_timeout_sec=1.0)
    assert reflected is not None
    assert debouncer.func_name == bounce._run_workflow_name

    raw_bounce_name = unique_name("ctx-raw-debounce-async")

    @DBOS.workflow(name=raw_bounce_name)
    async def raw_bounce(value: int) -> int:
        return value + 5

    raw_debouncer = Durable.Debouncer.create_async(raw_bounce)
    raw_debounced = await raw_debouncer.debounce_async(unique_name("raw-key"), 0.01, 1)
    assert await raw_debounced.get_result() == 6
    assert raw_debouncer.func_name == raw_bounce_name
