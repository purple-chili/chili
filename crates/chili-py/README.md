# Chili Sauce 🌶️

Python bindings for [Chili](https://purple-chili.github.io/)'s `EngineState`, powered by [PyO3](https://pyo3.rs/).

## Installation

```bash
pip install chili-sauce
```

Requires Python ≥ 3.10. Pip installs `polars>=1.39.3,<2` with the wheel.

## Quick Start

```python
from chili import ChiliEngine

engine = ChiliEngine()

# Evaluate expressions
engine.eval("1 + 2")  # => 3

# Variable management
engine.set_var("x", 42)
engine.get_var("x")  # => 42

# Work with Polars DataFrames
import polars as pl

df = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
engine.set_var("df", df)
engine.get_var("df")
```

## Lazy queries and shutdown

Enable lazy execution on the engine and request a lazy result for the query.

```python
with_data = ChiliEngine(pepper=True, lazy=True)
try:
    with_data.set_var("t", df)
    result = with_data.eval("select a from t where b>4", lazy=True)
    assert result.collect()["a"].to_list() == [2, 3]
finally:
    with_data.shutdown()
```

The Python LazyFrame keeps the native plan and its mapped shards alive.
Collection runs the Chili query before applying further Python operations,
so put selective filters and projections in the query. Repeated collections
rerun the native plan. The default `eval(..., lazy=False)` returns eager frames.
`query_plan` accepts Pepper syntax in either engine mode.

Call `shutdown()` when retiring an engine. It cancels pending jobs, waits for
workers, closes IPC handles and releases the listen port. Repeated calls are safe.
Use `stop_tcp_listener()` to release only the listener.

## IPC / Remote Queries

```python
# Open a handle to a remote Chili process
h = engine.open_handle("chili://:1800")

# Send synchronous queries
engine.sync(h, b"1+1")                # bytes  — sent as a raw string query
engine.sync(h, ["set", "a", 2])       # list   — sent as a function call (func, args…)
```

`sync` and `async_` can be called from several Python threads at once, each on
its own handle.

`init_tick` restores a missing plain log from its `.gz` archive before
publishing. The archive remains unchanged. A second writer cannot repair or
open an active log. `subscribe` initializes and replays the requested topics
only. Live row filters leave historical rows within those topics unfiltered.

## Features

- **Evaluate** Chili or Pepper expressions from Python
- **Variable management** — get, set, delete, and list variables
- **Polars integration** — pass DataFrames bidirectionally between Python and Chili
- **Partitioned storage** — write and load date-partitioned Parquet tables
- **IPC / TCP** — start a TCP listener for remote connections
- **Tick plant** — built-in pub/sub infrastructure for real-time data

## Type Mapping

| Python type         | Chili type  |
| ------------------- | ----------- |
| `int`               | `Int`       |
| `float`             | `Float`     |
| `bool`              | `Bool`      |
| `str`               | `Symbol`    |
| `bytes`             | `String`    |
| `None`              | `Null`      |
| `list`              | `MixedList` |
| `dict`              | `Dict`      |
| `datetime.date`     | `Date`      |
| `datetime.time`     | `Time`      |
| `datetime.datetime` | `Timestamp` |
| `datetime.timedelta` | `Duration` |
| `polars.DataFrame`  | `DataFrame` |

Python datetimes and timedeltas must fit in signed 64-bit nanoseconds.
Out-of-range values raise `OverflowError`.

`write_partitioned_df` and `write_partitioned_df_custom` return the incoming
shard's encoded size in bytes, even when merging it into an existing partition.
Every input frame must either omit the partition column or supply the exact
partition value on every row, with `pl.Date` for `date` and `pl.Int64` for
`year`. Null keys are rejected before publication.

`ChiliEngine.write_partitioned_df_batches` accepts an iterable of already
ordered Polars DataFrames and writes a date or year partition one row group at
a time. For example, this writes with full row groups of 65,536 rows and Zstd
compression.

```python
engine.write_partitioned_df_batches(
    batches, "/data/hdb", "trade", "2026.01.01", 65_536, overwrite=True
)
```

The iterable supplies at least one DataFrame to define the schema. Batches
use the same schema and are written in iteration order. The return value is
the published shard's size in bytes.

## Development

For buffers read or flushed concurrently, symbol-form `vstack` enables automatic
compaction by default. Configure it with
`engine.set_auto_compaction(interval_ms=250, target_rows=65536)`; a zero interval
disables future passes. Frequent table-replacing trims can prevent compaction
from completing. Empty-batch `upsertn` is an atomic retention option, but can copy
retained numeric data under the variable write lock. Parquet bytes also depend
on the snapshot's chunk layout, so identical dataframe values need not produce
identical files. See the [buffer and retention documentation](https://purple-chili.github.io/built-in-functions/df/#vstack)
and [Parquet writer documentation](https://purple-chili.github.io/built-in-functions/io/#wparquet).

```bash
# Build and install in development mode
maturin develop --release --manifest-path crates/chili-py/Cargo.toml

# Run tests
pytest crates/chili-py/tests/
```

In 0.11.4, `fsync_handle` raises the first non-interruption sync error without
reopening the log; durability is unknown after a failure. Bundled tickerplants
and subscribers use a separate message replay bound, supporting row stamping.
Upgrade both peers and update custom tickerplants to the four-field handshake;
new subscribers reject legacy replies. Previously duplicated or skipped data
requires rebuilding subscriber state from retained logs.

In 0.11.5, macOS wheels use Rust's system allocator; other platforms retain
mimalloc. This addresses the allocator-recursion path reported in mixed macOS
parallel tests; the affected full suite subsequently passed on 0.11.5. The CLI
allocator is unchanged. Log paths in subscription replies are Python `str`
again (0.11.4 returned `bytes`), while the message replay bound remains intact.

From 0.11.6, the extension enables mimalloc's `local_dynamic_tls` feature on
non-macOS platforms, avoiding glibc static-TLS exhaustion during late imports.
macOS retains the system allocator. Linux wheel release checks inspect TLS
relocations, and `Linux Python Candidate` builds native x86_64/ARM64 wheels
and tests late imports under synthetic static-TLS pressure without a loader
tunable or consumer import-order workaround.
