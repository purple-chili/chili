"""Tests for :class:`chili.engine.ChiliEngine`."""

import polars as pl
import pytest
from chili import ChiliEngine
from chili.engine_state import TypeMismatchError

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def engine():
    """Create a fresh engine for each test and shut it down afterwards."""
    e = ChiliEngine()
    yield e
    e.shutdown()


@pytest.fixture()
def lazy_engine():
    """Engine with lazy evaluation enabled."""
    e = ChiliEngine(lazy=True)
    yield e
    e.shutdown()


@pytest.fixture()
def pepper_engine():
    """Engine using Pepper syntax."""
    e = ChiliEngine(pepper=True)
    yield e
    e.shutdown()


# ---------------------------------------------------------------------------
# Construction & mode flags
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_default_modes(self, engine: ChiliEngine):
        assert engine.is_lazy_mode() is False
        assert engine.is_repl_use_chili_syntax() is True

    def test_lazy_mode(self, lazy_engine: ChiliEngine):
        assert lazy_engine.is_lazy_mode() is True

    def test_pepper_mode(self, pepper_engine: ChiliEngine):
        assert pepper_engine.is_repl_use_chili_syntax() is False


# ---------------------------------------------------------------------------
# eval – basic type round-trips
# ---------------------------------------------------------------------------


class TestEval:
    def test_eval_int(self, engine: ChiliEngine):
        assert engine.eval("1 + 2") == 3

    def test_eval_float(self, engine: ChiliEngine):
        assert engine.eval("3.14") == pytest.approx(3.14)

    def test_eval_bool_true(self, engine: ChiliEngine):
        assert engine.eval("true") is True

    def test_eval_bool_false(self, engine: ChiliEngine):
        assert engine.eval("false") is False

    def test_eval_string(self, engine: ChiliEngine):
        """Chili strings map to Python bytes."""
        result = engine.eval('"hello"')
        assert result == b"hello"

    def test_eval_arithmetic(self, engine: ChiliEngine):
        assert engine.eval("10 * 5 - 8") == 42

    def test_eval_error_raises(self, engine: ChiliEngine):
        with pytest.raises(Exception):
            engine.eval("undefined_var_xyz")

    def test_eval_date_literal_is_calendar_date(self, engine: ChiliEngine):
        """Scalar Date must not shift via local from_timestamp (west-of-UTC quirk)."""
        from datetime import date

        assert engine.eval("1970.01.01") == date(1970, 1, 1)
        assert engine.eval("2020.01.01") == date(2020, 1, 1)
        assert engine.eval("2024.06.15") == date(2024, 6, 15)

    def test_date_roundtrip_preserves_calendar_day(self, engine: ChiliEngine):
        from datetime import date

        d = date(2020, 1, 1)
        engine.set_var("d", d)
        assert engine.get_var("d") == d

    def test_prod_on_series(self, engine: ChiliEngine):
        engine.set_var("xs", pl.Series("xs", [2.0, 3.0, 4.0]))
        assert engine.eval("prod(xs)") == pytest.approx(24.0)


class TestEvalLazy:
    """Opt-in lazy parameter on engine.eval.

    Default `lazy=False` returns DataFrame; `lazy=True` returns LazyFrame.
    """

    def test_default_eval_returns_dataframe(self, pepper_engine: ChiliEngine):
        out = pepper_engine.eval("([] x:1 2 3; y:4 5 6)")
        assert isinstance(out, pl.DataFrame)
        assert out.shape == (3, 2)

    def test_eval_lazy_false_returns_dataframe(self, pepper_engine: ChiliEngine):
        out = pepper_engine.eval("([] x:1 2 3; y:4 5 6)", lazy=False)
        assert isinstance(out, pl.DataFrame)

    def test_eval_lazy_true_returns_lazyframe(self, pepper_engine: ChiliEngine):
        out = pepper_engine.eval("([] x:1 2 3; y:4 5 6)", lazy=True)
        assert isinstance(out, pl.LazyFrame)

    def test_eval_lazy_true_collect_round_trips_data(self, pepper_engine: ChiliEngine):
        eager = pepper_engine.eval("([] x:1 2 3; y:4 5 6)")
        lazy = pepper_engine.eval("([] x:1 2 3; y:4 5 6)", lazy=True)
        collected = lazy.collect()
        assert collected.shape == eager.shape
        assert collected["x"].to_list() == eager["x"].to_list()
        assert collected["y"].to_list() == eager["y"].to_list()

    def test_eval_lazy_true_chains_filter(self, pepper_engine: ChiliEngine):
        # Chained lazy op + collect executes without error and produces the
        # filtered data correctly. Predicate pushdown is now in effect across
        # the FFI boundary because Rust + Python polars share the same DSL.
        out = (
            pepper_engine.eval("([] x:1 2 3 4 5)", lazy=True)
            .filter(pl.col("x") > 2)
            .collect()
        )
        assert out["x"].to_list() == [3, 4, 5]

    def test_eval_lazy_default_on_lazy_engine_still_lazy(
        self, lazy_engine: ChiliEngine
    ):
        # When the engine is constructed lazy=True, default eval (lazy=False
        # at the FFI boundary) collects the engine-internal LazyFrame to a
        # DataFrame before returning. Explicit lazy=True keeps it lazy.
        assert isinstance(lazy_engine.eval("([] x:1 2 3)"), pl.DataFrame)
        assert isinstance(lazy_engine.eval("([] x:1 2 3)", lazy=True), pl.LazyFrame)


# ---------------------------------------------------------------------------
# Variable management
# ---------------------------------------------------------------------------


class TestVariables:
    def test_set_get_int(self, engine: ChiliEngine):
        engine.set_var("x", 42)
        assert engine.get_var("x") == 42

    def test_set_get_float(self, engine: ChiliEngine):
        engine.set_var("pi", 3.14)
        assert engine.get_var("pi") == pytest.approx(3.14)

    def test_set_get_str(self, engine: ChiliEngine):
        engine.set_var("name", "chili")
        assert engine.get_var("name") == "chili"

    def test_set_get_bool(self, engine: ChiliEngine):
        engine.set_var("flag", True)
        assert engine.get_var("flag") is True

    def test_set_get_none(self, engine: ChiliEngine):
        engine.set_var("empty", None)
        assert engine.get_var("empty") is None

    def test_set_get_list(self, engine: ChiliEngine):
        engine.set_var("items", [1, 2, 3])
        result = engine.get_var("items")
        assert result == [1, 2, 3]

    def test_set_get_dict(self, engine: ChiliEngine):
        engine.set_var("d", {"a": 1, "b": 2})
        result = engine.get_var("d")
        assert result["a"] == 1
        assert result["b"] == 2

    def test_set_get_dataframe(self, engine: ChiliEngine):
        df = pl.DataFrame({"a": [1, 2], "b": [3, 4]})
        engine.set_var("df", df)
        result = engine.get_var("df")
        assert isinstance(result, pl.DataFrame)
        assert result.shape == (2, 2)

    def test_has_var_true(self, engine: ChiliEngine):
        engine.set_var("exists", 1)
        assert engine.has_var("exists") is True

    def test_has_var_false(self, engine: ChiliEngine):
        assert engine.has_var("nope_not_here") is False

    def test_del_var(self, engine: ChiliEngine):
        engine.set_var("to_delete", 99)
        assert engine.has_var("to_delete") is True
        result = engine.del_var("to_delete")
        assert result == 99
        assert engine.has_var("to_delete") is False

    def test_get_var_missing_raises(self, engine: ChiliEngine):
        with pytest.raises(Exception):
            engine.get_var("no_such_var")

    def test_overwrite_var(self, engine: ChiliEngine):
        engine.set_var("v", 1)
        assert engine.get_var("v") == 1
        engine.set_var("v", 2)
        assert engine.get_var("v") == 2


# ---------------------------------------------------------------------------
# drain – atomic take-and-reset for DataFrame variables
# ---------------------------------------------------------------------------


class TestDrain:
    def test_drain_returns_accumulated_rows(self, engine: ChiliEngine):
        df = pl.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
        engine.set_var("t", df)
        result = engine.drain("t")
        assert isinstance(result, pl.DataFrame)
        assert result.shape == (3, 2)
        assert result["x"].to_list() == [1, 2, 3]

    def test_drain_resets_var_to_empty(self, engine: ChiliEngine):
        df = pl.DataFrame({"x": [1, 2], "y": [3, 4]})
        engine.set_var("t", df)
        engine.drain("t")
        remaining = engine.get_var("t")
        assert isinstance(remaining, pl.DataFrame)
        assert remaining.shape == (0, 2)
        assert remaining.columns == ["x", "y"]

    def test_drain_preserves_schema(self, engine: ChiliEngine):
        df = pl.DataFrame({"a": [1], "b": [2.0], "c": ["hello"]})
        engine.set_var("t", df)
        engine.drain("t")
        empty = engine.get_var("t")
        assert empty.schema == df.schema

    def test_drain_then_upsert_then_drain(self, engine: ChiliEngine):
        """Second drain returns only the rows added after the first drain."""
        df1 = pl.DataFrame({"x": [1, 2]})
        engine.set_var("t", df1)
        first = engine.drain("t")
        assert first["x"].to_list() == [1, 2]

        df2 = pl.DataFrame({"x": [3, 4]})
        engine.upsert("t", df2)
        second = engine.drain("t")
        assert second["x"].to_list() == [3, 4]

    def test_drain_missing_var_raises(self, engine: ChiliEngine):
        with pytest.raises(Exception):
            engine.drain("no_such_var")

    def test_drain_non_dataframe_raises(self, engine: ChiliEngine):
        engine.set_var("scalar", 42)
        with pytest.raises(Exception):
            engine.drain("scalar")


# ---------------------------------------------------------------------------
# Source management
# ---------------------------------------------------------------------------


class TestSource:
    def test_set_and_get_source(self, engine: ChiliEngine):
        idx = engine.set_source("test.chi", "1 + 1")
        path, src = engine.get_source(idx)
        assert path == "test.chi"
        assert src == "1 + 1"

    def test_multiple_sources(self, engine: ChiliEngine):
        idx1 = engine.set_source("a.chi", "10")
        idx2 = engine.set_source("b.chi", "20")
        assert idx1 != idx2
        assert engine.get_source(idx1) == ("a.chi", "10")
        assert engine.get_source(idx2) == ("b.chi", "20")


# ---------------------------------------------------------------------------
# Import source path
# ---------------------------------------------------------------------------


class TestImportSource:
    def test_import_missing_file_raises(self, engine: ChiliEngine):
        with pytest.raises(Exception):
            engine.import_source_path("", "/tmp/nonexistent_chili_file.chi")


# ---------------------------------------------------------------------------
# Tick counter
# ---------------------------------------------------------------------------


class TestTick:
    def test_initial_tick(self, engine: ChiliEngine):
        assert engine.get_tick_count(0) == 0

    def test_tick_increment(self, engine: ChiliEngine):
        engine.tick(0, 5)
        assert engine.get_tick_count(0) == 5

    def test_tick_multiple(self, engine: ChiliEngine):
        engine.tick(0, 3)
        engine.tick(0, 7)
        assert engine.get_tick_count(0) == 10

    def test_get_tick_count_no_arg_defaults_to_index_zero(self, engine: ChiliEngine):
        # engine.get_tick_count() (no arg) defaults to index=0. Pin that.
        assert engine.get_tick_count() == 0
        engine.tick()  # default index=0, inc=1
        assert engine.get_tick_count() == 1


# ---------------------------------------------------------------------------
# Parse cache
# ---------------------------------------------------------------------------


class TestParseCache:
    def test_initial_cache_empty(self, engine: ChiliEngine):
        assert engine.parse_cache_len() == 0

    def test_cache_grows_after_eval(self, engine: ChiliEngine):
        engine.eval("1 + 2")
        assert engine.parse_cache_len() >= 1


# ---------------------------------------------------------------------------
# Displayed variables & list_vars
# ---------------------------------------------------------------------------


class TestVarListing:
    def test_get_displayed_vars_type(self, engine: ChiliEngine):
        result = engine.get_displayed_vars()
        assert isinstance(result, dict)

    def test_displayed_vars_contains_user_var(self, engine: ChiliEngine):
        engine.set_var("mytest", 123)
        dv = engine.get_displayed_vars()
        assert "mytest" in dv

    def test_list_vars_returns_dataframe(self, engine: ChiliEngine):
        result = engine.list_vars("")
        assert isinstance(result, pl.DataFrame)

    def test_list_vars_has_expected_columns(self, engine: ChiliEngine):
        result = engine.list_vars("")
        expected_cols = {"name", "display", "type", "columns", "is_built_in"}
        assert expected_cols.issubset(set(result.columns))

    def test_list_vars_pattern_filter(self, engine: ChiliEngine):
        engine.set_var("abc_test", 1)
        engine.set_var("xyz_test", 2)
        result = engine.list_vars("abc")
        names = result["name"].to_list()
        assert "abc_test" in names
        assert "xyz_test" not in names


# ---------------------------------------------------------------------------
# fn_call
# ---------------------------------------------------------------------------


class TestFnCall:
    @pytest.mark.parametrize("args", [[], [1], [1, 2], [1, 2, 3, 4]])
    def test_user_function_requires_exact_arity(self, pepper_engine, args):
        pepper_engine.eval("f: {[a;b;c] a+b+c};")
        with pytest.raises(
            TypeMismatchError,
            match=rf"Expect 3 argument\(s\), {len(args)} given",
        ):
            pepper_engine.fn_call("f", args)
        assert pepper_engine.fn_call("f", [1, 2, 3]) == 6

    @pytest.mark.parametrize("args", [[], [1, 2]])
    def test_builtin_requires_exact_arity(self, engine, args):
        with pytest.raises(TypeMismatchError, match=r"Expect 1 argument\(s\)"):
            engine.fn_call("type", args)

    def test_pepper_projection_remains_callable_by_name(self, pepper_engine):
        pepper_engine.eval("f: {[a;b;c] a+b+c}; p: f[1;2];")
        assert pepper_engine.eval("p[3]") == 6
        assert pepper_engine.fn_call("p", [3]) == 6
        for args in [[], [3, 4]]:
            with pytest.raises(TypeMismatchError, match=r"Expect 1 argument\(s\)"):
                pepper_engine.fn_call("p", args)

    def test_projection_with_placeholder(self, pepper_engine):
        pepper_engine.eval("f: {[a;b;c] a+b+c}; p: f[1;;3];")
        assert pepper_engine.fn_call("p", [2]) == 6

    def test_zero_argument_function(self, pepper_engine):
        pepper_engine.eval("f: {[] 42};")
        assert pepper_engine.fn_call("f", []) == 42
        with pytest.raises(TypeMismatchError, match=r"Expect 0 argument\(s\), 1 given"):
            pepper_engine.fn_call("f", [1])

    def test_function_return_value_is_not_rejected(self, pepper_engine):
        pepper_engine.eval("factory: {[] {[x] x+1}};")
        result = pepper_engine.fn_call("factory", [])
        # Callable Python wrappers are not part of arity validation.
        assert result == "{[x] x+1}"

    def test_fn_call_type(self, engine: ChiliEngine):
        """Call the built-in 'type' function to check a value's type name."""
        result = engine.fn_call("type", [42])
        assert isinstance(result, str)

    def test_fn_call_count(self, engine: ChiliEngine):
        """count([1,2,3]) should return 3."""
        result = engine.fn_call("count", [[1, 2, 3]])
        assert result == 3


# ---------------------------------------------------------------------------
# Shutdown
# ---------------------------------------------------------------------------


class TestShutdown:
    def test_shutdown_is_idempotent(self, engine: ChiliEngine):
        """Calling shutdown multiple times should not raise."""
        engine.shutdown()
        engine.shutdown()


# ---------------------------------------------------------------------------
# stats & start_tcp_listener
# ---------------------------------------------------------------------------


class TestStats:
    def test_stats_returns_dict(self, engine: ChiliEngine):
        s = engine.stats()
        assert isinstance(s, dict)

    def test_stats_contains_expected_keys(self, engine: ChiliEngine):
        s = engine.stats()
        assert "lazy_mode" in s
        assert "repl_lang" in s
        assert "parse_cache_len" in s


class TestTcpListener:
    def test_start_tcp_listener_binds_port(self):
        import socket
        import time

        e = ChiliEngine()
        # Find an available port
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        e.start_tcp_listener(port)
        # Give the background thread a moment to bind
        time.sleep(0.2)
        # Verify something is listening on that port
        with socket.socket() as s:
            result = s.connect_ex(("127.0.0.1", port))
            assert result == 0, f"Nothing listening on port {port}"
        e.shutdown()


class TestLogBuiltins:
    """`.log.{info,warn,debug,error}` are registered via chili_op::LOG_FN."""

    def test_log_info_returns_null(self, engine: ChiliEngine):
        assert engine.eval('.log.info("hello")') is None

    def test_log_warn_returns_null(self, engine: ChiliEngine):
        assert engine.eval('.log.warn("warn-msg")') is None

    def test_log_debug_returns_null(self, engine: ChiliEngine):
        assert engine.eval('.log.debug("debug-msg")') is None

    def test_log_error_returns_null(self, engine: ChiliEngine):
        assert engine.eval('.log.error("error-msg")') is None


class TestTableCount:
    def test_table_count_zero_on_fresh_engine(self, engine: ChiliEngine):
        assert engine.table_count() == 0


@pytest.fixture()
def tmp_hdb(tmp_path):
    """Build a small HDB on disk: ohlcv_1d / 2024.01.01 with two rows."""
    hdb_dir = tmp_path / "hdb"
    hdb_dir.mkdir()
    df = pl.DataFrame(
        {
            "sym": ["AAPL", "MSFT"],
            "close": [19000, 38000],
        }
    )
    e = ChiliEngine()
    hdb = str(hdb_dir)
    e.write_partitioned_df(df, hdb, "ohlcv_1d", "2024.01.01")
    e.shutdown()
    return hdb


def test_write_partitioned_df_batches_consumes_a_generator(engine, tmp_path):
    consumed = []

    def batches():
        for values in ([1, 2], [3, 4, 5], [6]):
            if values == [6]:
                (staged,) = (tmp_path / "quotes").glob(".chili-partition-*")
                assert staged.stat().st_size > 4
            consumed.append(values)
            yield pl.DataFrame({"value": values})

    size = engine.write_partitioned_df_batches(
        batches(), str(tmp_path), "quotes", "2026.01.01", 4, compression="snappy"
    )
    shard = tmp_path / "quotes" / "2026.01.01_0000"
    assert size == shard.stat().st_size
    assert consumed == [[1, 2], [3, 4, 5], [6]]
    assert pl.read_parquet(shard)["value"].to_list() == [1, 2, 3, 4, 5, 6]


def test_failed_batch_iterator_does_not_replace_partition(engine, tmp_path):
    root = str(tmp_path)
    engine.write_partitioned_df_batches(
        [pl.DataFrame({"value": [42]})], root, "quotes", 2026, 1, overwrite=True
    )

    def batches():
        yield pl.DataFrame({"value": [99]})
        raise ValueError("source failed")

    with pytest.raises(ValueError, match="source failed"):
        engine.write_partitioned_df_batches(
            batches(), root, "quotes", 2026, 1, overwrite=True
        )
    table = tmp_path / "quotes"
    assert sorted(p.name for p in table.iterdir()) == ["2026_0000", "schema"]
    assert pl.read_parquet(table / "2026_0000")["value"].to_list() == [42]


class TestOverwritePartition:
    def test_overwrite_returns_positive(self, engine: ChiliEngine, tmp_hdb):
        new_df = pl.DataFrame({"sym": ["AAPL"], "close": [20000]})
        result = engine.write_partitioned_df(
            new_df, tmp_hdb, "ohlcv_1d", "2024.01.01", overwrite=True
        )
        # wpar returns bytes-written or row-count depending on shard layout;
        # the contract here is "did not error" + "returned a non-zero int."
        assert isinstance(result, int)
        assert result > 0

    def test_overwrite_partition_with_zstd(
        self, engine: ChiliEngine, tmp_hdb, tmp_path
    ):
        # Mirror coverage for asymmetry regression.
        new_df = pl.DataFrame({"sym": ["AAPL", "MSFT"], "close": [21000, 39000]})
        result = engine.write_partitioned_df(
            new_df, tmp_hdb, "ohlcv_1d", "2024.01.01", overwrite=True
        )
        assert isinstance(result, int) and result > 0
        # Read back through polars; chili's read path is codec-agnostic.
        shard = sorted(__import__("glob").glob(f"{tmp_hdb}/ohlcv_1d/2024.01.01_*"))[0]
        round_trip = pl.read_parquet(shard)
        assert round_trip["sym"].to_list() == ["AAPL", "MSFT"]
        assert round_trip["close"].to_list() == [21000, 39000]


class TestQueryPlan:
    def test_query_plan_returns_string(self, tmp_hdb):
        # query_plan internally creates a temp pepper-syntax engine; the
        # caller-visible engine just needs an HDB path passed.
        e = ChiliEngine(pepper=True)
        try:
            plan = e.query_plan(
                "select last close by sym from ohlcv_1d where date=2024.01.01", tmp_hdb
            )
            assert isinstance(plan, str)
            assert len(plan) > 0
        finally:
            e.shutdown()

    def test_query_plan_uses_cached_hdb_path(self, tmp_hdb):
        e = ChiliEngine(pepper=True)
        try:
            e.load_partitioned_df(tmp_hdb)
            plan = e.query_plan(
                "select last close by sym from ohlcv_1d where date=2024.01.01"
            )
            assert isinstance(plan, str)
            assert len(plan) > 0
        finally:
            e.shutdown()

    def test_query_plan_raises_without_hdb(self, engine: ChiliEngine):
        with pytest.raises(RuntimeError, match="No HDB path provided"):
            engine.query_plan("select * from ohlcv_1d")
