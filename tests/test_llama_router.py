"""The llama-router adapter against a fake llama-server that mimics router mode."""

from __future__ import annotations

import json
import os
import signal
import sys

import pytest

from tests.helpers import FAKES, free_port, wait_for
from vrambiter._http import HttpError
from vrambiter.adapters.llama_router import LlamaRouterClient, LlamaRouterDriver
from vrambiter.config import RestartPolicy
from vrambiter.gpu import FakeGpu
from vrambiter.managed import ManagedProcess
from vrambiter.units import GiB

ROUTER = os.path.join(FAKES, "llama_router.py")


@pytest.fixture
def gpu(tmp_path):
    return FakeGpu("24GiB", path=tmp_path / "gpu.json", reap_dead=True)


def router_process(gpu: FakeGpu, port: int, **config) -> ManagedProcess:
    cfg = {"models": {"gemma": 6 * GiB, "qwen": 4 * GiB}, "load_delay": 0.1}
    cfg.update(config)
    return ManagedProcess(
        "llama",
        [sys.executable, ROUTER, str(gpu._path), str(port), json.dumps(cfg)],
        restart=RestartPolicy.NEVER,
        kill_grace_s=2,
    )


@pytest.fixture
async def router(gpu):
    port = free_port()
    proc = router_process(
        gpu, port, fail=["broken"], models={"gemma": 6 * GiB, "qwen": 4 * GiB, "broken": GiB}
    )
    client = LlamaRouterClient(f"http://127.0.0.1:{port}", timeout=5)
    driver = LlamaRouterDriver(
        client,
        {"gemma-4": "gemma", "qwen": "qwen", "broken": "broken"},
        gpu=gpu,
        process=proc,
        load_timeout_s=20,
        start_timeout_s=20,
        poll_interval_s=0.05,
    )
    yield proc, client, driver
    await proc.stop()


async def test_client_endpoints(router):
    proc, client, driver = router
    await driver._ensure_running()
    assert client.health()
    models = client.models()
    assert set(models) == {"gemma", "qwen", "broken"}
    assert models["gemma"].status == "unloaded"
    with pytest.raises(HttpError) as info:
        client.load("nope")
    assert info.value.status == 400 and "not found" in str(info.value)


async def test_load_measures_the_child_instance_and_unload_removes_it(router, gpu):
    proc, client, driver = router
    result = await driver.load("gemma-4")
    assert result.vram_bytes == 6 * GiB
    assert len(result.pids) == 1
    (child,) = result.pids
    assert gpu.usage(child) == 6 * GiB
    assert client.models()["gemma"].status == "loaded"
    assert driver.root_pids() == {proc.pid}
    # Loading what is already loaded is a no-op that still answers (with the same instance).
    again = await driver.load("gemma-4")
    assert again.pids == result.pids
    await driver.unload("gemma-4")
    assert client.models()["gemma"].status == "unloaded"
    await wait_for(lambda: child not in gpu.process_usage(0))
    await driver.unload("gemma-4")  # idempotent


async def test_failed_load_raises(router):
    _, _, driver = router
    with pytest.raises(RuntimeError, match="failed to load broken"):
        await driver.load("broken")


async def test_poll_reports_external_changes(router):
    proc, client, driver = router
    assert await driver.poll() is None  # router not running yet
    await driver._ensure_running()
    assert await driver.poll() == {"gemma-4": "unloaded", "qwen": "unloaded", "broken": "unloaded"}
    client.load("qwen")  # behind the arbiter's back (a request with autoload, say)
    await wait_for(lambda: client.models()["qwen"].status == "loaded")
    states = await driver.poll()
    assert states["qwen"] == "loaded"
    assert client.probe("qwen") == "alive" and client.probe("gemma") == "unloaded"


async def test_dead_instance_listed_as_loaded_is_detected_and_reloaded(router, gpu):
    proc, client, driver = router
    first = await driver.load("gemma-4")
    (child,) = first.pids
    os.kill(child, signal.SIGKILL)  # the child crashes; the router still says "loaded"
    await wait_for(lambda: child not in gpu.process_usage(0))
    assert client.models()["gemma"].status == "loaded"
    assert client.probe("gemma") == "dead"
    assert (await driver.poll())["gemma-4"] == "dead"
    # The stale entry was unloaded, so the next load starts a fresh instance.
    await wait_for(lambda: client.models()["gemma"].status == "unloaded")
    second = await driver.load("gemma-4")
    assert second.pids and second.pids != first.pids
    assert second.vram_bytes == 6 * GiB


async def test_dead_instance_without_recorded_pids_is_found_by_probe(router, gpu):
    proc, client, driver = router
    await driver._ensure_running()
    client.load("qwen")  # loaded behind our back: no pids recorded
    await wait_for(lambda: client.models()["qwen"].status == "loaded")
    import psutil

    (child,) = [c.pid for c in psutil.Process(proc.pid).children()]
    os.kill(child, signal.SIGKILL)
    await wait_for(lambda: client.probe("qwen") == "dead")
    driver.probe_interval_s = 0
    assert (await driver.poll())["qwen"] == "dead"


async def test_load_of_a_dead_listed_model_reloads_it(router, gpu):
    proc, client, driver = router
    first = await driver.load("qwen")
    (child,) = first.pids
    os.kill(child, signal.SIGKILL)
    await wait_for(lambda: client.probe("qwen") == "dead")
    second = await driver.load("qwen")  # no poll in between: load itself must notice
    assert second.pids != first.pids and client.probe("qwen") == "alive"


async def test_fallback_measurement_uses_free_memory_delta(gpu):
    port = free_port()
    proc = router_process(gpu, port)
    driver = LlamaRouterDriver(
        LlamaRouterClient(f"http://127.0.0.1:{port}"),
        {"qwen": "qwen"},
        gpu=gpu,
        process=proc,
        load_timeout_s=20,
        poll_interval_s=0.05,
        children=lambda pid: set(),
    )
    try:
        result = await driver.load("qwen")
        assert result.pids == frozenset()
        assert result.vram_bytes == 4 * GiB
    finally:
        await proc.stop()


async def test_router_not_managed_by_us(gpu):
    port = free_port()
    proc = router_process(gpu, port)
    await proc.start()
    try:
        driver = LlamaRouterDriver(
            LlamaRouterClient(f"http://127.0.0.1:{port}"),
            {"qwen": "qwen"},
            gpu=gpu,
            load_timeout_s=20,
            poll_interval_s=0.05,
        )
        await wait_for(driver.client.health, timeout=10)
        assert driver.root_pids() == frozenset()  # not looked for yet
        result = await driver.load("qwen")
        # Found by its listening port: the model's instance is measured exactly, by pid.
        assert driver.root_pids() == {proc.pid}
        assert result.vram_bytes == 4 * GiB and len(result.pids) == 1
        await driver.force_stop()  # nothing to stop: not ours
        assert proc.running
    finally:
        await proc.stop()


async def test_unknown_router_model(router):
    _, _, driver = router
    driver.models["ghost"] = "ghost"
    with pytest.raises(RuntimeError, match="no model 'ghost'"):
        await driver.load("ghost")


# --------------------------------------------------------------------------- autoload and API key


@pytest.fixture
async def keyed_router(gpu):
    """A router with an API key and slow loads, so a load in progress can be watched."""
    port = free_port()
    proc = router_process(
        gpu,
        port,
        api_key="sekrit",
        load_delay=1.0,
        fail=["broken"],
        models={"qwen": 4 * GiB, "broken": GiB},
    )
    url = f"http://127.0.0.1:{port}"
    client = LlamaRouterClient(url, timeout=5, api_key="sekrit")
    driver = LlamaRouterDriver(
        client,
        {"qwen": "qwen", "broken": "broken"},
        gpu=gpu,
        process=proc,
        load_timeout_s=20,
        start_timeout_s=20,
        poll_interval_s=0.05,
    )
    await driver._ensure_running()
    yield client, driver, url
    await proc.stop()


def chat(url: str, model: str, key: str = "sekrit") -> None:
    """A client request that names an unloaded model: the router autoloads it."""
    import contextlib

    from vrambiter._http import request_json

    with contextlib.suppress(HttpError):  # a failed autoload answers 500
        request_json(
            "POST",
            f"{url}/v1/chat/completions",
            {"model": model},
            timeout=20,
            headers={"Authorization": f"Bearer {key}"},
        )


async def test_api_key_is_sent_and_required(keyed_router):
    client, _, url = keyed_router
    assert set(client.models()) == {"qwen", "broken"}
    with pytest.raises(HttpError) as info:
        LlamaRouterClient(url, timeout=5).models()
    assert info.value.status == 401


async def test_router_autoload_is_reported_and_adopted(keyed_router, gpu):
    import asyncio

    client, driver, url = keyed_router
    request = asyncio.create_task(asyncio.to_thread(chat, url, "qwen"))
    await wait_for(lambda: client.models()["qwen"].status == "loading")
    states = await driver.poll()
    assert states["qwen"] == "loading"
    assert driver.instance_bytes("qwen") == 0  # its child has not allocated yet

    def no_second_load(model):
        raise AssertionError(f"adopting a load must not start another ({model})")

    client.load = no_second_load
    result = await driver.load("qwen")  # what the arbiter does once it has made room
    assert result.vram_bytes == 4 * GiB and len(result.pids) == 1
    await request
    assert (await driver.poll())["qwen"] == "loaded"


async def test_a_failed_autoload_is_not_retried_by_the_adapter(keyed_router):
    import asyncio

    client, driver, url = keyed_router
    request = asyncio.create_task(asyncio.to_thread(chat, url, "broken"))
    await wait_for(lambda: client.models()["broken"].status == "loading")
    assert (await driver.poll())["broken"] == "loading"
    await request  # the load failed (no room, say) before the arbiter admitted it
    with pytest.raises(RuntimeError, match="own load of broken did not complete"):
        await driver.load("broken")
    assert client.models()["broken"].status == "unloaded"


async def test_poll_reports_a_model_serving_a_request_as_busy(keyed_router):
    from vrambiter._http import request_json

    client, driver, url = keyed_router
    await driver.load("qwen")
    assert (await driver.poll())["qwen"] == "loaded"
    auth = {"Authorization": "Bearer sekrit"}
    request_json("POST", f"{url}/test/busy", {"model": "qwen", "busy": True}, headers=auth)
    assert (await driver.poll())["qwen"] == "busy"
    request_json("POST", f"{url}/test/busy", {"model": "qwen", "busy": False}, headers=auth)
    assert (await driver.poll())["qwen"] == "loaded"


async def test_poll_during_our_own_unload_does_not_report_a_dead_instance(router):
    proc, client, driver = router
    first = await driver.load("gemma-4")
    real_unload = client.unload
    polled: list[dict[str, str] | None] = []

    def unload_then_poll(model: str) -> None:
        # The child is on its way out while the router still lists it loaded: the window a
        # poll used to misread as a crash.
        (child,) = first.pids
        os.kill(child, signal.SIGKILL)
        polled.append(driver._poll_blocking())
        real_unload(model)

    client.unload = unload_then_poll
    await driver.unload("gemma-4")
    assert polled and "gemma-4" not in (polled[0] or {})
