"""A recovered tickerplant must be writable and preserve every archived frame."""

import gzip
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import polars as pl
import pytest
from chili import ChiliEngine, ChiliError


def start(engine, path):
    engine.init_tick(
        {"trade": pl.DataFrame(schema={"n": pl.Int64})},
        str(path.parent) + "/",
        path.name,
    )


def publish(engine, i):
    engine.publish("trade", pl.DataFrame({"n": [i]}))


def test_create_log_restores_archive_and_resumes(tmp_path):
    plain = tmp_path / "2026.07.22"
    archive = tmp_path / "2026.07.22.gz"
    first = ChiliEngine(pepper=True)
    start(first, plain)
    publish(first, 1)
    first.shutdown()
    original = gzip.compress(plain.read_bytes())
    archive.write_bytes(original)
    plain.unlink()

    for n in (2, 3):
        e = ChiliEngine(pepper=True)
        start(e, plain)
        assert e.get_var(".tick.msgLog") == str(plain)
        assert e.get_tick_count(0) == n - 1
        publish(e, n)
        e.shutdown()
        assert archive.read_bytes() == original
        assert e.fn_call(".broker.validateSeqStrict", [str(plain), True]) == n
    rows = e.fn_call("replay", [str(plain), 0, 3, [], False, 0])
    assert [message[2]["n"].item() for message in rows] == [1, 2, 3]


def test_failed_recovery_preserves_archive_without_publishing(tmp_path):
    path = tmp_path / "log.gz"
    original = gzip.compress(b"bad log")
    path.write_bytes(original)
    e = ChiliEngine(pepper=True)
    with pytest.raises(ChiliError):
        start(e, tmp_path / "log")
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == original
    e.shutdown()


def test_second_start_and_repair_cannot_truncate_an_active_log(tmp_path):
    path = tmp_path / "log"
    writer, other = ChiliEngine(pepper=True), ChiliEngine(pepper=True)
    start(writer, path)
    publish(writer, 0)
    gate = Barrier(2)

    def append():
        gate.wait(timeout=10)
        for i in range(1, 101):
            publish(writer, i)

    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(append)
        gate.wait(timeout=10)
        with pytest.raises(ChiliError, match="open for writing"):
            start(other, path)
        with pytest.raises(ChiliError, match="open for writing"):
            other.fn_call(".broker.validateSeq", [str(path), False])
        pending.result()
    writer.shutdown()
    assert other.fn_call(".broker.validateSeqStrict", [str(path), True]) == 101
    messages = other.fn_call("replay", [str(path), 0, 101, [], False, 0])
    assert [m[2]["n"].item() for m in messages] == list(range(101))
    other.shutdown()


def test_truncated_archive_cannot_become_a_writable_log(tmp_path):
    path = tmp_path / "log.gz"
    original = gzip.compress(b"\xff" + bytes(7) + b"partial")
    path.write_bytes(original)
    e = ChiliEngine(pepper=True)
    try:
        with pytest.raises(ChiliError, match="frame header"):
            e.fn_call(".broker.validateSeqStrict", [str(path), False])
        with pytest.raises(ChiliError, match="frame header"):
            start(e, tmp_path / "log")
        assert list(tmp_path.iterdir()) == [path]
        assert path.read_bytes() == original
    finally:
        e.shutdown()


def test_failed_rotation_keeps_the_active_log_and_counter(tmp_path):
    writer, other = ChiliEngine(pepper=True), ChiliEngine(pepper=True)
    try:
        start(writer, tmp_path / "active")
        start(other, tmp_path / "busy")
        publish(writer, 0)
        with pytest.raises(ChiliError, match="open for writing"):
            writer.roll_tick_log(str(tmp_path) + "/", "busy")
        assert writer.get_var(".tick.msgLog") == str(tmp_path / "active")
        assert writer.get_tick_count(0) == 1
        publish(writer, 1)
    finally:
        writer.shutdown()
        other.shutdown()
    assert (
        other.fn_call(".broker.validateSeqStrict", [str(tmp_path / "active"), True])
        == 2
    )
