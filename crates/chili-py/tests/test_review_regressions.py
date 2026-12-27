"""End-to-end regression cases for partition, query, and engine lifetime fixes."""

import gc
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from threading import Barrier

import polars as pl
import pytest

from chili import ChiliEngine, ChiliError


@pytest.fixture
def engine():
    e = ChiliEngine(pepper=True)
    try:
        yield e
    finally:
        e.shutdown()


def frame(n):
    return pl.DataFrame({"n": [n]})


def test_concurrent_first_append_and_merge_preserve_all_rows(tmp_path):
    gate = Barrier(6)

    def append(i):
        e = ChiliEngine()
        try:
            gate.wait(timeout=10)
            if i % 3 == 0:
                return e.write_partitioned_df_batches(
                    [frame(i)], str(tmp_path), "quotes", "2024.01.01", 1
                )
            return e.write_partitioned_df_custom(
                frame(i),
                str(tmp_path),
                "quotes",
                "2024.01.01",
                rechunk=i % 3 == 1,
                compression="snappy",
            )
        finally:
            e.shutdown()

    with ThreadPoolExecutor(6) as pool:
        assert all(pool.map(append, range(6)))
    files = list((tmp_path / "quotes").glob("2024.01.01_*"))
    assert sorted(pl.read_parquet(files)["n"].to_list()) == list(range(6))
    assert not list((tmp_path / "quotes").glob(".chili-partition-*"))


def test_literal_hdb_and_table_names(engine, tmp_path):
    for root, table in [("history[1]", "trade[1]"), ("history1", "trade1")]:
        db = tmp_path / root
        db.mkdir()
        for i in (0, 1):
            size = engine.write_partitioned_df(frame(i), str(db), table, "2024.01.01")
            shard = db / table / f"2024.01.01_{i:04}"
            assert size == shard.stat().st_size
            assert pl.read_parquet(shard, glob=False)["n"].to_list() == [i]
    engine.write_partitioned_df(
        frame(2), str(tmp_path / "history[1]"), "trade[1]", "2024.01.01", overwrite=True
    )
    assert len(list((tmp_path / "history1/trade1").glob("2024*"))) == 2
    assert len(list((tmp_path / "history[1]/trade[1]").glob("2024*"))) == 1


def test_relative_roots_resolve_at_write_time(engine, tmp_path, monkeypatch):
    for i in (0, 1):
        db = tmp_path / str(i) / "hdb"
        db.mkdir(parents=True)
        monkeypatch.chdir(db.parent)
        engine.write_partitioned_df(
            frame(i), "hdb", "daily", "2024.01.01", overwrite=True
        )
        engine.write_partitioned_df_batches(
            [frame(i)], "hdb", "annual", 2024, 1, overwrite=True
        )
    for i in (0, 1):
        db = tmp_path / str(i) / "hdb"
        for path in ("daily/2024.01.01_0000", "annual/2024_0000"):
            assert pl.read_parquet(db / path)["n"].to_list() == [i]


def test_retargeted_database_symlink(engine, tmp_path):
    alias = tmp_path / "current"
    for i in (0, 1):
        root = tmp_path / str(i)
        root.mkdir()
        try:
            alias.symlink_to(root, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"cannot create directory symlinks: {exc}")
        engine.write_partitioned_df(frame(i), str(alias), "trade", 2024, overwrite=True)
        alias.unlink()
    for i in (0, 1):
        assert pl.read_parquet(tmp_path / str(i) / "trade/2024_0000")["n"].item() == i


@pytest.mark.parametrize(
    "key,values",
    [
        ("date", ["2024.01.01", "2024.01.02", "2024.01.03"]),
        ("year", ["2022", "2023", "2024"]),
    ],
)
def test_partition_predicates_intersect(engine, tmp_path, key, values):
    for i, value in enumerate(values):
        part = int(value) if key == "year" else value
        engine.write_partitioned_df_batches([frame(i)], str(tmp_path), "trade", part, 1)
    engine.load_partitioned_df(str(tmp_path))
    files = sorted((tmp_path / "trade").glob("*_*"))
    engine.set_var("memory", pl.read_parquet(files))
    a, b, c = values
    for left, right, expected in [
        (f"={a}", f"={b}", []),
        (f"={a}", f" in {b} {c}", []),
        (f" in {a} {b}", f" in {b} {c}", [1]),
        (f" in {a} {c}", f">={b}", [2]),
        (f"={b}", f"={b}", [1]),
    ]:
        for first, second in [(left, right), (right, left)]:
            q = f"select n from trade where {key}{first}, {key}{second}"
            reference = engine.eval(q.replace("from trade", "from memory"))
            assert reference["n"].to_list() == expected, q
            assert engine.eval(q).equals(reference), q


@pytest.mark.parametrize(
    "part,key,wrong",
    [
        (2024, "year", pl.Series([2025])),
        (2024, "year", pl.Series([None], dtype=pl.Int64)),
        (2024, "year", pl.Series(["2024"])),
        ("2024.01.01", "date", pl.Series([date(2024, 1, 2)])),
        ("2024.01.01", "date", pl.Series([None], dtype=pl.Date)),
        ("2024.01.01", "date", pl.Series(["2024.01.01"])),
    ],
)
def test_partition_key_validation_precedes_publication(
    engine, tmp_path, part, key, wrong
):
    args = str(tmp_path), "trade", part
    engine.write_partitioned_df(frame(0), *args)
    bad = pl.DataFrame({key: wrong, "n": [2]})
    with pytest.raises(ChiliError, match="partition column"):
        engine.write_partitioned_df(bad, *args, overwrite=True)
    with pytest.raises(ChiliError, match="partition column"):
        engine.write_partitioned_df_batches([frame(1), bad], *args, 1, overwrite=True)
    assert pl.read_parquet(tmp_path / "trade" / f"{part}_0000")["n"].to_list() == [0]


def test_year_mount_during_staging_and_historical_dates(engine, tmp_path):
    db = str(tmp_path)
    engine.write_partitioned_df(frame(1), db, "annual", 2024)
    for i, day in enumerate(("1960.01.01", "1975.01.01", "2024.01.01")):
        engine.write_partitioned_df(frame(i), db, "daily", day)

    def staged():
        yield frame(2)
        engine.load_partitioned_df(db)
        assert engine.eval("select n from annual where year=2024").rows() == [(1,)]
        assert engine.eval("select n from daily where date<=1975.01.01").rows() == [
            (0,),
            (1,),
        ]

    engine.write_partitioned_df_batches(staged(), db, "annual", 2025, 1)


def test_native_lazy_query_roundtrip_and_pinned_snapshot(tmp_path):
    e = ChiliEngine(pepper=True, lazy=True)
    data = pl.DataFrame({"n": [1, 2, 3, 4], "v": [4, 3, 2, 1]})
    e.set_var("t", data)
    assert e.eval("select n from t where n>1").rows() == [(2,), (3,), (4,)]
    plan = e.eval("select from t where n>1", lazy=True)
    assert isinstance(plan, pl.LazyFrame)
    assert plan.filter(pl.col("v") < 3).select("n").head(1).collect().rows() == [(3,)]
    assert plan.select(pl.len()).collect().item() == 3
    e.write_partitioned_df(data, str(tmp_path), "trade", "2024.01.01")
    e.load_partitioned_df(str(tmp_path))
    pinned = e.eval("select n from trade where date=2024.01.01", lazy=True)
    e.write_partitioned_df(
        data.head(1), str(tmp_path), "trade", "2024.01.01", overwrite=True
    )
    e.shutdown()
    assert pinned.collect().rows() == [(1,), (2,), (3,), (4,)]
    assert pinned.collect().height == 4


def test_query_plan_uses_pepper_by_default(tmp_path):
    e = ChiliEngine()
    data = pl.DataFrame({"sym": ["a", "a"], "close": [2, 3]})
    e.write_partitioned_df(data, str(tmp_path), "prices", "2024.01.01")
    assert "close" in e.query_plan(
        "select last close by sym from prices where date=2024.01.01", str(tmp_path)
    )
    e.shutdown()


def test_reject_lossy_conversions(engine):
    engine.set_var("t", frame(1))
    for limit in [4294967296, -4294967297]:
        with pytest.raises(ChiliError, match="query limit"):
            engine.eval(f"select from t limit {limit}")
    for year in [1500, 2500]:
        with pytest.raises(OverflowError, match="nanosecond range"):
            engine.set_var("dt", datetime(year, 1, 1, tzinfo=timezone.utc))
        with pytest.raises(ChiliError, match="nanosecond range"):
            engine.eval(f"{year}.01.01D00:00:00")
    for days in [120000, -120000]:
        with pytest.raises(OverflowError, match="nanosecond range"):
            engine.set_var("delta", timedelta(days=days))
        with pytest.raises(ChiliError, match="nanosecond range"):
            engine.eval(f"{days}D00:00:00")


def test_transient_sources_do_not_accumulate(engine):
    source_id = engine.set_source("saved.pep", "40+2")
    engine.eval('failLater: {[] sqrt["cached function"]}', "definition.pep")
    for i in range(700):
        engine.eval(f"{i}+1")
    assert engine.parse_cache_len() == 256
    assert engine.get_source(source_id) == ("saved.pep", "40+2")
    assert engine.get_source(source_id + 1) == ("", "")
    with pytest.raises(ChiliError, match="cached function") as failure:
        engine.eval("failLater[]", "caller.pep")
    assert "caller.pep:1:1" in str(failure.value)
    assert '{[] sqrt["cached function"]}\n    ^' in str(failure.value)


def test_shutdown_cancels_pending_jobs():
    e = ChiliEngine(pepper=True, job_interval=10)
    e.eval(".test.fired: 0; .test.marker: {[] .test.fired: 1}")
    e.add_at_time(
        ".test.marker", datetime.now(timezone.utc) + timedelta(milliseconds=150)
    )
    e.shutdown()
    e.shutdown()
    time.sleep(0.25)
    assert e.get_var(".test.fired") == 0


def test_listener_restart_and_drop_release_socket():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    e = ChiliEngine()
    e.start_tcp_listener(port)
    e.stop_tcp_listener()
    e.start_tcp_listener(port)
    e.start_tcp_listener(0)
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))
    e.start_tcp_listener(port)
    del e
    gc.collect()
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))
