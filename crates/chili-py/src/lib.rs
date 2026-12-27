//! Python bindings for [`chili_core::EngineState`].
//!
//! This module exposes the Chili evaluation engine to Python via PyO3.
//! It handles bidirectional conversion between Python and Chili types:
//!
//! | Python type            | Chili type        |
//! |------------------------|-------------------|
//! | `bool`                 | `Boolean`         |
//! | `int`                  | `I64`             |
//! | `float`                | `F64`             |
//! | `str`                  | `Symbol`          |
//! | `bytes`                | `String`          |
//! | `datetime.date`        | `Date`            |
//! | `datetime.time`        | `Time`            |
//! | `datetime.datetime`    | `Timestamp`       |
//! | `datetime.timedelta`   | `Duration`        |
//! | `dict`                 | `Dict`            |
//! | `list` / `tuple`       | `MixedList`       |
//! | `polars.Series`        | `Series`          |
//! | `polars.DataFrame`     | `DataFrame`       |
//! | `polars.LazyFrame`     | `LazyFrame`       |
//! | `polars.Expr`          | `Expr`            |
//! | `None`                 | `Null`            |

use std::process;
use std::sync::Arc;

// macOS extensions can coexist with other native allocators in the host.
// Use the system allocator there to avoid the mimalloc v3 constructor crash.
// Other platforms retain mimalloc with dynamic TLS for late-loaded extensions.
// Neither choice replaces Python's allocator.
#[cfg(target_os = "macos")]
#[global_allocator]
static GLOBAL: std::alloc::System = std::alloc::System;

#[cfg(not(target_os = "macos"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use chili_core::constant::{NS_IN_DAY, UNIX_EPOCH_DAY};
use chili_core::utils::guard_eval;
use chili_core::{EngineState, SpicyError, SpicyObj, Stack};
use chili_op::{BUILT_IN_FN, LOG_FN, OrderedPartitionWriter};
use chrono::{DateTime, Datelike, Duration, NaiveDate, NaiveTime, Timelike, Utc};
use indexmap::IndexMap;
use polars::frame::DataFrame;
use pyo3::exceptions::{PyOverflowError, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyDate, PyDateTime, PyDelta, PyDict, PyFloat, PyInt, PyList, PyString, PyTime,
    PyTuple, PyTzInfo,
};
use pyo3::{create_exception, intern};
use pyo3_polars::{PyDataFrame, PySeries};

// ---------------------------------------------------------------------------
// Exception hierarchy (all inherit from `ChiliError` → `RuntimeError`)
// ---------------------------------------------------------------------------
create_exception!(chili, ChiliError, PyRuntimeError);
create_exception!(chili, ChiliParseError, ChiliError);
create_exception!(chili, ChiliEvalError, ChiliError);
create_exception!(chili, PartitionError, ChiliError);
create_exception!(chili, TypeMismatchError, ChiliError);
create_exception!(chili, NameError, ChiliError);
create_exception!(chili, SerializationError, ChiliError);

/// Convert a [`chili_core::SpicyError`] into the most specific Python exception.
fn spicy_error_to_pyerr(err: &chili_core::SpicyError) -> PyErr {
    use chili_core::SpicyError;
    match err {
        SpicyError::ParserErr(_) => ChiliParseError::new_err(err.to_string()),
        SpicyError::MissingParCondErr(_) => PartitionError::new_err(err.to_string()),
        SpicyError::EvalErr(_) => ChiliEvalError::new_err(err.to_string()),
        SpicyError::NameErr(_) => NameError::new_err(err.to_string()),
        SpicyError::MismatchedTypeErr(..)
        | SpicyError::MismatchedArgTypeErr(..)
        | SpicyError::MismatchedArgNumErr(..)
        | SpicyError::MismatchedArgNumFnErr(..) => TypeMismatchError::new_err(err.to_string()),
        SpicyError::NotAbleToSerializeErr(_)
        | SpicyError::DeserializationErr(_)
        | SpicyError::NotAbleToDeserializeErr(_) => SerializationError::new_err(err.to_string()),
        _ => ChiliError::new_err(err.to_string()),
    }
}

/// Convenience wrapper: map a `SpicyResult<T>` to a `PyResult<T>`.
fn map_spicy_error<T>(r: Result<T, chili_core::SpicyError>) -> PyResult<T> {
    r.map_err(|e| spicy_error_to_pyerr(&e))
}

/// Recursively strip `Return` wrappers so the inner value can be converted.
fn unwrap_return(mut o: SpicyObj) -> SpicyObj {
    while let SpicyObj::Return(inner) = o {
        o = *inner;
    }
    o
}

// Use named JSON variants for expressions. PyExpr's binary serialization can
// silently decode an aggregation as a different operation across Polars versions.
fn expr_from_py(any: &Bound<'_, PyAny>) -> PyResult<SpicyObj> {
    let kwargs = PyDict::new(any.py());
    kwargs.set_item("format", "json")?;
    let json = any
        .getattr("meta")?
        .call_method("serialize", (), Some(&kwargs))?
        .extract::<String>()?;
    serde_json::from_str(&json)
        .map(SpicyObj::Expr)
        .map_err(|e| {
            TypeMismatchError::new_err(format!(
                "Cannot convert polars.Expr to Chili; incompatible expression format: {e}"
            ))
        })
}

fn expr_to_py(py: Python<'_>, expr: polars::prelude::Expr) -> PyResult<Py<PyAny>> {
    let json = serde_json::to_string(&expr).map_err(|e| {
        TypeMismatchError::new_err(format!("Cannot serialize Chili expression: {e}"))
    })?;
    let source = py.import("io")?.getattr("StringIO")?.call1((json,))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("format", "json")?;
    Ok(py
        .import("polars")?
        .getattr("Expr")?
        .call_method("deserialize", (source,), Some(&kwargs))?
        .unbind())
}

/// Convert a Python object into the equivalent [`SpicyObj`].
///
/// Order matters: `PyBool` must be checked before `PyInt` (bool is a
/// subclass of int in Python), and `PyDateTime` before `PyDate`.
fn spicy_from_py_bound(any: &Bound<'_, PyAny>) -> PyResult<SpicyObj> {
    if any.is_instance_of::<PyBool>() {
        Ok(SpicyObj::Boolean(any.extract::<bool>()?))
        // TODO: this heap allocs on failure
    } else if any.is_instance_of::<PyInt>() {
        match any.extract::<i64>() {
            Ok(v) => Ok(SpicyObj::I64(v)),
            Err(e) => Err(e),
        }
    } else if any.is_instance_of::<PyFloat>() {
        Ok(SpicyObj::F64(any.extract::<f64>()?))
    } else if any.is_instance_of::<PyString>() {
        let value = any.extract::<&str>()?;
        Ok(SpicyObj::Symbol(value.to_string()))
    } else if any.is_instance_of::<PyBytes>() {
        let value = any.cast::<PyBytes>()?;
        Ok(SpicyObj::String(String::from_utf8(
            value.as_bytes().to_vec(),
        )?))
    } else if any.hasattr(intern!(any.py(), "_s"))? {
        let series = any.extract::<PySeries>()?.into();
        Ok(SpicyObj::Series(series))
    } else if any.hasattr(intern!(any.py(), "_df"))? {
        let df = any.extract::<PyDataFrame>()?.into();
        Ok(SpicyObj::DataFrame(df))
    } else if any.hasattr(intern!(any.py(), "_pyexpr"))? {
        expr_from_py(any)
    } else if any.is_none() {
        Ok(SpicyObj::Null)
    } else if any.is_instance_of::<PyDateTime>() {
        let datetime: DateTime<Utc> = any.extract()?;
        Ok(SpicyObj::Timestamp(
            datetime
                .timestamp_nanos_opt()
                .ok_or_else(|| PyOverflowError::new_err("timestamp out of nanosecond range"))?,
        ))
    } else if any.is_instance_of::<PyDate>() {
        let date = any.cast::<PyDate>()?;
        let dt: NaiveDate = date.extract()?;
        Ok(SpicyObj::Date(dt.num_days_from_ce() - UNIX_EPOCH_DAY))
    } else if any.is_instance_of::<PyTime>() {
        let time = any.cast::<PyTime>()?;
        let dt: NaiveTime = time.extract()?;
        Ok(SpicyObj::Time(
            dt.nanosecond() as i64 + dt.num_seconds_from_midnight() as i64 * 1_000_000_000,
        ))
    } else if any.is_instance_of::<PyDelta>() {
        let delta: Duration = any.extract()?;
        Ok(SpicyObj::Duration(delta.num_nanoseconds().ok_or_else(
            || PyOverflowError::new_err("duration out of nanosecond range"),
        )?))
    } else if any.is_instance_of::<PyDict>() {
        let py_dict = any.cast::<PyDict>()?;
        let mut dict = IndexMap::with_capacity(py_dict.len());
        for (k, v) in py_dict.into_iter() {
            let k = match k.extract::<&str>() {
                Ok(s) => s.to_string(),
                Err(_) => {
                    return Err(ChiliError::new_err(format!(
                        "Requires str as key, got {:?}",
                        k.get_type()
                    )));
                }
            };
            let v = spicy_from_py_bound(&v)?;
            dict.insert(k, v);
        }
        Ok(SpicyObj::Dict(dict))
    } else if any.is_instance_of::<PyList>() {
        let py_list = any.cast::<PyList>()?;
        let mut k_list = Vec::with_capacity(py_list.len());
        for py_any in py_list {
            k_list.push(spicy_from_py_bound(&py_any)?);
        }
        Ok(SpicyObj::MixedList(k_list))
    } else if any.is_instance_of::<PyTuple>() {
        let py_tuple = any.cast::<PyTuple>()?;
        let mut k_tuple = Vec::with_capacity(py_tuple.len());
        for py_any in py_tuple {
            k_tuple.push(spicy_from_py_bound(&py_any)?);
        }
        Ok(SpicyObj::MixedList(k_tuple))
    } else {
        Err(ChiliError::new_err(format!(
            "Unsupported Python type for chili conversion: {}",
            any.get_type().name()?
        )))
    }
}

// Python and Rust Polars need not share a serialized DSL schema. Retain the
// native plan (including pinned file mappings) until Python collects it.
#[pyclass(frozen)]
struct NativeQuery {
    plan: polars::prelude::LazyFrame,
    pid: u32,
}

#[pymethods]
impl NativeQuery {
    fn collect(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        if self.pid != process::id() {
            return Err(PyRuntimeError::new_err(
                "cannot collect an inherited Chili plan after fork",
            ));
        }
        py.detach(|| {
            map_spicy_error(guard_eval("lazy collect", || {
                self.plan
                    .clone()
                    .collect()
                    .map(PyDataFrame)
                    .map_err(|e| SpicyError::EvalErr(e.to_string()))
            }))
        })
    }
}

/// Convert a [`SpicyObj`] into the equivalent Python object.
fn spicy_to_py(py: Python<'_>, obj: SpicyObj) -> PyResult<Py<PyAny>> {
    let obj = unwrap_return(obj);
    match obj {
        SpicyObj::Null => Ok(py.None()),
        SpicyObj::Boolean(v) => Ok(v.into_pyobject(py)?.to_owned().into_any().unbind()),
        SpicyObj::U8(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        SpicyObj::I16(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        SpicyObj::I32(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        SpicyObj::I64(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        SpicyObj::F32(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        SpicyObj::F64(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        // String => Python Bytes
        SpicyObj::String(v) => Ok(v.as_bytes().into_pyobject(py)?.into_any().unbind()),
        SpicyObj::Symbol(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        // Date => Python datetime.date (calendar days from CE epoch; never
        // from_timestamp, which localizes and shifts the day west of UTC).
        SpicyObj::Date(v) => {
            let Some(ndt) = NaiveDate::from_num_days_from_ce_opt(v + UNIX_EPOCH_DAY) else {
                return Err(ChiliError::new_err(format!(
                    "date day offset {} is out of range",
                    v
                )));
            };
            Ok(PyDate::new(py, ndt.year(), ndt.month() as u8, ndt.day() as u8)?
                .into_any()
                .unbind())
        }
        // Time => Python datetime.time
        SpicyObj::Time(v) => {
            let seconds = v / 1000000000;
            let microseconds = v % 1000000000 / 1000;
            let hour = seconds / 3600 % 24;
            let minute = seconds / 60 % 60;
            let second = seconds % 60;
            Ok(PyTime::new(
                py,
                hour as u8,
                minute as u8,
                second as u8,
                microseconds as u32,
                Some(&PyTzInfo::utc(py).unwrap()),
            )?
            .into_any()
            .unbind())
        }
        // Datetime => Python datetime.datetime
        SpicyObj::Datetime(v) => Ok(PyDateTime::from_timestamp(
            py,
            v as f64 / 1000.0,
            Some(&PyTzInfo::utc(py).unwrap()),
        )?
        .into_any()
        .unbind()),
        // Timestamp => Python datetime.datetime
        SpicyObj::Timestamp(v) => Ok(PyDateTime::from_timestamp(
            py,
            v as f64 / 1000000000.0,
            Some(&PyTzInfo::utc(py).unwrap()),
        )?
        .into_any()
        .unbind()),
        // Duration => Python timedelta
        SpicyObj::Duration(v) => {
            // timedelta's canonical form: days carries the sign, seconds and
            // microseconds are non-negative (-1 s is days=-1, seconds=86399).
            let days = v.div_euclid(NS_IN_DAY);
            let rem = v.rem_euclid(NS_IN_DAY);
            let seconds = rem / 1_000_000_000;
            let microseconds = rem % 1_000_000_000 / 1000;
            Ok(PyDelta::new(
                py,
                days as i32,
                seconds as i32,
                microseconds as i32,
                false,
            )?
            .into_any()
            .unbind())
        }
        // MixedList => Python list
        SpicyObj::MixedList(items) => {
            let mut list = Vec::with_capacity(items.len());
            for it in items {
                list.push(spicy_to_py(py, it)?);
            }
            Ok(PyList::new(py, &list)?.into_any().unbind())
        }
        SpicyObj::Dict(map) => {
            let d = PyDict::new(py);
            for (k, v) in map {
                d.set_item(k, spicy_to_py(py, v)?)?;
            }
            Ok(d.into_any().unbind())
        }
        SpicyObj::DataFrame(df) => Ok(PyDataFrame(df).into_pyobject(py)?.into_any().unbind()),
        SpicyObj::Series(s) => Ok(PySeries(s).into_pyobject(py)?.into_any().unbind()),
        SpicyObj::Err(msg) => Err(ChiliError::new_err(msg)),
        SpicyObj::LazyFrame(mut lf) => {
            let schema = py.detach(|| {
                map_spicy_error(guard_eval("lazy schema", || {
                    lf.collect_schema()
                        .map_err(|e| SpicyError::EvalErr(e.to_string()))
                }))
            })?;
            let empty = PyDataFrame(DataFrame::empty_with_schema(&schema));
            let query = Py::new(
                py,
                NativeQuery {
                    plan: lf,
                    pid: process::id(),
                },
            )?;
            Ok(py
                .import("chili.engine")?
                .getattr("_lazy_from_native")?
                .call1((query, empty))?
                .unbind())
        }
        SpicyObj::Expr(expr) => expr_to_py(py, expr),
        other => Ok(other.to_string().into_pyobject(py)?.into_any().unbind()),
    }
}

/// Chili evaluation engine; mirrors Rust ``chili_core::EngineState``.
#[pyclass(name = "EngineState")]
struct PyEngineState {
    inner: Arc<EngineState>,
    init_pid: u32,
}

impl Drop for PyEngineState {
    fn drop(&mut self) {
        if self.init_pid == process::id() {
            self.inner.shutdown();
        } else {
            // The inherited worker handles and mutexes cannot be joined or
            // dropped safely in a fork child. The OS reclaims its private copy.
            std::mem::forget(Arc::clone(&self.inner));
        }
    }
}

impl PyEngineState {
    /// Guard against use in a forked child process.
    ///
    /// Rust mutexes / rwlocks are **not** fork-safe.  If the PID has
    /// changed since construction we refuse to operate and suggest
    /// `multiprocessing.get_context('spawn')`.
    fn check_fork(&self) -> PyResult<()> {
        let current_pid = process::id();
        if self.init_pid != current_pid {
            return Err(PyRuntimeError::new_err(format!(
                "EngineState is not fork-safe. Created in PID {} but running in PID {}. \
                 Use multiprocessing.get_context('spawn') instead of 'fork', \
                 or create a new EngineState in each child process.",
                self.init_pid,
                std::process::id(),
            )));
        }
        Ok(())
    }
}

#[pymethods]
impl PyEngineState {
    /// Create a new engine.
    ///
    /// * `debug`  – enable debug-level logging.
    /// * `lazy`   – enable lazy evaluation mode.
    /// * `pepper` – use Pepper syntax instead of Chili.
    /// * `job_interval` – job scheduler polling interval in milliseconds (0 = disabled).
    /// * `memory_limit` – memory limit in MB (0 = unlimited).
    #[new]
    #[pyo3(signature = (debug=false, lazy=false, pepper=false, job_interval=0, memory_limit=0.0, compaction_interval=250, compaction_target_rows=65536))]
    fn new(
        debug: bool,
        lazy: bool,
        pepper: bool,
        job_interval: u64,
        memory_limit: f64,
        compaction_interval: u64,
        compaction_target_rows: usize,
    ) -> PyResult<Self> {
        let mut state = EngineState::new(debug, lazy, pepper);
        map_spicy_error(state.set_auto_compaction(compaction_interval, compaction_target_rows))?;
        if job_interval > 0 {
            state.set_interval(job_interval);
        }
        if memory_limit > 0.0 {
            state.set_memory_limit(memory_limit);
        }
        state.register_fn(&LOG_FN);
        state.register_fn(&BUILT_IN_FN);
        let arc = Arc::new(state);
        map_spicy_error(arc.set_arc_self(Arc::clone(&arc)))?;
        arc.start_job_scheduler();
        arc.start_memory_monitor();
        Ok(Self {
            inner: arc,
            init_pid: process::id(),
        })
    }

    /// Evaluate a Chili or Pepper expression string (same as the REPL).
    fn eval(&self, py: Python<'_>, source: &str, src_path: &str) -> PyResult<Py<PyAny>> {
        self.check_fork()?;
        let obj = py.detach(move || {
            let mut stack = Stack::new(None, 0, 0, "");
            let args = SpicyObj::String(source.to_string());
            map_spicy_error(guard_eval("Python eval", || {
                self.inner.eval(&mut stack, &args, src_path)
            }))
        });
        spicy_to_py(py, obj?)
    }

    /// Retrieve a variable by name, converted to a Python object.
    fn get_var(&self, py: Python<'_>, id: &str) -> PyResult<Py<PyAny>> {
        self.check_fork()?;
        let obj = py.detach(move || map_spicy_error(self.inner.get_var(id)));
        spicy_to_py(py, obj?)
    }

    /// Set or overwrite a variable in the engine.
    fn set_var(&self, id: &str, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.check_fork()?;
        let obj = spicy_from_py_bound(&value)?;
        map_spicy_error(self.inner.set_var(id, obj))
    }

    /// Return `True` if the variable exists.
    fn has_var(&self, id: &str) -> PyResult<bool> {
        self.check_fork()?;
        map_spicy_error(self.inner.has_var(id))
    }

    /// Delete a variable and return its last value.
    fn del_var(&self, py: Python<'_>, id: &str) -> PyResult<Py<PyAny>> {
        self.check_fork()?;
        let obj = map_spicy_error(self.inner.del_var(id))?;
        spicy_to_py(py, obj)
    }

    /// Register a pre-eval hook for inbound IPC requests.
    fn set_pre_eval_hook(&self, name: &str) -> PyResult<()> {
        self.check_fork()?;
        self.inner.set_pre_eval_hook(Some(name.to_string()));
        Ok(())
    }

    /// Clear the pre-eval hook.
    fn clear_pre_eval_hook(&self) -> PyResult<()> {
        self.check_fork()?;
        self.inner.set_pre_eval_hook(None);
        Ok(())
    }

    /// Register a post-eval audit hook for inbound IPC requests.
    fn set_post_eval_hook(&self, name: &str) -> PyResult<()> {
        self.check_fork()?;
        self.inner.set_post_eval_hook(Some(name.to_string()));
        Ok(())
    }

    /// Clear the post-eval hook.
    fn clear_post_eval_hook(&self) -> PyResult<()> {
        self.check_fork()?;
        self.inner.set_post_eval_hook(None);
        Ok(())
    }

    /// Return the registered post-eval hook name, if any.
    fn get_post_eval_hook(&self) -> PyResult<Option<String>> {
        self.check_fork()?;
        Ok(self.inner.get_post_eval_hook())
    }

    /// Register an inbound IPC conn-open hook.
    fn set_on_conn_open_hook(&self, name: &str) -> PyResult<()> {
        self.check_fork()?;
        self.inner.set_on_conn_open_hook(Some(name.to_string()));
        Ok(())
    }

    /// Clear the inbound IPC conn-open hook.
    fn clear_on_conn_open_hook(&self) -> PyResult<()> {
        self.check_fork()?;
        self.inner.set_on_conn_open_hook(None);
        Ok(())
    }

    /// Return the registered conn-open hook name, if any.
    fn get_on_conn_open_hook(&self) -> PyResult<Option<String>> {
        self.check_fork()?;
        Ok(self.inner.get_on_conn_open_hook())
    }

    /// Register an inbound IPC conn-close hook.
    fn set_on_conn_close_hook(&self, name: &str) -> PyResult<()> {
        self.check_fork()?;
        self.inner.set_on_conn_close_hook(Some(name.to_string()));
        Ok(())
    }

    /// Clear the inbound IPC conn-close hook.
    fn clear_on_conn_close_hook(&self) -> PyResult<()> {
        self.check_fork()?;
        self.inner.set_on_conn_close_hook(None);
        Ok(())
    }

    /// Return the registered conn-close hook name, if any.
    fn get_on_conn_close_hook(&self) -> PyResult<Option<String>> {
        self.check_fork()?;
        Ok(self.inner.get_on_conn_close_hook())
    }

    /// Register a bad-message hook for corrupt/apply-failed frames.
    fn set_on_bad_msg_hook(&self, name: &str) -> PyResult<()> {
        self.check_fork()?;
        self.inner.set_on_bad_msg_hook(Some(name.to_string()));
        Ok(())
    }

    /// Clear the bad-message hook.
    fn clear_on_bad_msg_hook(&self) -> PyResult<()> {
        self.check_fork()?;
        self.inner.set_on_bad_msg_hook(None);
        Ok(())
    }

    /// Return the registered bad-message hook name, if any.
    fn get_on_bad_msg_hook(&self) -> PyResult<Option<String>> {
        self.check_fork()?;
        Ok(self.inner.get_on_bad_msg_hook())
    }

    /// Outbound queue mode / frame bound for Publishing subscribers:
    /// `< 0` direct blocking write, `0` queued unbounded (default), `> 0` shed above n frames.
    fn set_subscriber_queue_max(&self, n: i64) -> PyResult<()> {
        self.check_fork()?;
        self.inner.set_subscriber_queue_max(n);
        Ok(())
    }

    /// Byte bound on a Publishing subscriber's queue (`0` = none).
    fn set_subscriber_queue_max_bytes(&self, n: i64) -> PyResult<()> {
        self.check_fork()?;
        self.inner.set_subscriber_queue_max_bytes(n);
        Ok(())
    }

    /// Grace window in ms a queue must stay over a bound before the subscriber is shed (`0` = at once).
    fn set_subscriber_queue_grace_ms(&self, ms: i64) -> PyResult<()> {
        self.check_fork()?;
        self.inner.set_subscriber_queue_grace_ms(ms);
        Ok(())
    }

    /// Set inbound IPC eval wall-clock timeout in milliseconds (`0` = off).
    fn set_eval_timeout_ms(&self, ms: i64) -> PyResult<()> {
        self.check_fork()?;
        self.inner.set_eval_timeout_ms(ms);
        Ok(())
    }

    /// Return the inbound IPC eval timeout in milliseconds (`0` = off).
    fn eval_timeout_ms(&self) -> PyResult<i64> {
        self.check_fork()?;
        Ok(self.inner.eval_timeout_ms())
    }

    /// Return the registered pre-eval hook name, if any.
    fn get_pre_eval_hook(&self) -> PyResult<Option<String>> {
        self.check_fork()?;
        Ok(self.inner.get_pre_eval_hook())
    }

    /// Enable or disable deactivating scheduled jobs after a fire error.
    fn set_jobs_deactivate_on_error(&self, enabled: bool) -> PyResult<()> {
        self.check_fork()?;
        self.inner.set_jobs_deactivate_on_error(enabled);
        Ok(())
    }

    /// Return whether jobs are deactivated after a fire error.
    fn jobs_deactivate_on_error(&self) -> PyResult<bool> {
        self.check_fork()?;
        Ok(self.inner.jobs_deactivate_on_error())
    }

    /// Atomically take the accumulated DataFrame for a variable and reset it
    /// to a 0-row frame with the same schema.
    ///
    /// Returns the DataFrame that was accumulated since the last drain (or
    /// since subscribe). The variable remains defined with an empty frame.
    fn drain(&self, py: Python<'_>, id: &str) -> PyResult<Py<PyAny>> {
        self.check_fork()?;
        let obj = py.detach(move || map_spicy_error(self.inner.drain(id)));
        spicy_to_py(py, obj?)
    }

    /// Append rows to an existing DataFrame variable, or create it.
    ///
    /// Returns the number of rows appended.
    fn upsert(&self, id: &str, value: Bound<'_, PyAny>) -> PyResult<i64> {
        self.check_fork()?;
        let obj = spicy_from_py_bound(&value)?;
        let obj = map_spicy_error(self.inner.upsert_var(id, &obj))?;
        Ok(*obj.i64().unwrap_or(&0i64))
    }

    /// Insert rows into a DataFrame variable, deduplicating by `by` columns.
    ///
    /// Returns the net change in row count.
    fn insert(&self, id: &str, value: Bound<'_, PyAny>, by: Vec<String>) -> PyResult<i64> {
        self.check_fork()?;
        let obj = spicy_from_py_bound(&value)?;
        let by = by.iter().map(|s| s.as_str()).collect::<Vec<&str>>();
        let obj = map_spicy_error(self.inner.insert_var(id, &obj, &by))?;
        Ok(*obj.i64().unwrap_or(&0i64))
    }

    /// Return engine statistics as a Python dict.
    fn stats(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.check_fork()?;
        let stats = map_spicy_error(self.inner.stats())?;
        spicy_to_py(py, stats)
    }

    /// Import and evaluate a source file from the filesystem.
    fn import_source_path(
        &self,
        py: Python<'_>,
        relative: &str,
        path: &str,
    ) -> PyResult<Py<PyAny>> {
        self.check_fork()?;
        let obj = py.detach(move || map_spicy_error(self.inner.import_source_path(relative, path)));
        spicy_to_py(py, obj?)
    }

    /// Register an in-memory source string under the given logical path.
    fn set_source(&self, path: &str, src: &str) -> PyResult<usize> {
        self.check_fork()?;
        map_spicy_error(self.inner.set_source(path, src))
    }

    /// Retrieve a registered source by index as a `(path, source)` tuple.
    fn get_source(&self, index: usize) -> PyResult<(String, String)> {
        self.check_fork()?;
        map_spicy_error(self.inner.get_source(index))
    }

    /// Shut down the engine: stop the TCP listener and force-close all handles.
    /// Automatic compaction is stopped and an in-flight pass is joined.
    fn shutdown(&self, py: Python<'_>) {
        // In a forked child this engine is a copy of the parent's: its locks
        // may be held by threads that do not exist here (deadlock), and its
        // sockets are shared with the parent, so shutting them down would cut
        // the parent's live connections. Leave everything alone, silently.
        if self.init_pid != process::id() {
            return;
        }
        py.detach(|| self.inner.shutdown());
    }

    /// Set the automatic compaction interval in milliseconds (0 disables it).
    #[pyo3(signature = (interval_ms=250, target_rows=65536))]
    fn set_auto_compaction(&self, py: Python<'_>, interval_ms: u64, target_rows: usize) -> PyResult<()> {
        self.check_fork()?;
        py.detach(|| map_spicy_error(self.inner.set_auto_compaction(interval_ms, target_rows)))
    }

    /// Return a `{name: display_string}` dict for all variables.
    fn get_displayed_vars(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.check_fork()?;
        let m = map_spicy_error(self.inner.get_displayed_vars())?;
        let d = PyDict::new(py);
        for (k, v) in m {
            d.set_item(k, v)?;
        }
        Ok(d.into_any().unbind())
    }

    /// List variables as a `polars.DataFrame` filtered by name prefix.
    fn list_vars(&self, py: Python<'_>, pattern: &str) -> PyResult<Py<PyAny>> {
        self.check_fork()?;
        let df: DataFrame = map_spicy_error(self.inner.list_vars(pattern))?;
        Ok(PyDataFrame(df).into_pyobject(py)?.into_any().unbind())
    }

    /// Return the number of entries in the LRU parse cache.
    fn parse_cache_len(&self) -> PyResult<usize> {
        // Safe to read, but keep behavior consistent.
        self.check_fork()?;
        Ok(self.inner.parse_cache_len())
    }

    /// Return the tick counter at the given index (default 0).
    #[pyo3(signature = (index=0))]
    fn get_tick_count(&self, index: usize) -> PyResult<i64> {
        self.check_fork()?;
        map_spicy_error(self.inner.get_tick_count(index))
    }

    /// Increment the tick counter at `index` by `inc` and return the updated value.
    ///
    /// Increments are atomic across concurrent inbound connections.
    #[pyo3(signature = (index=0, inc=1))]
    fn tick(&self, py: Python<'_>, index: usize, inc: i64) -> PyResult<Py<PyAny>> {
        self.check_fork()?;
        let obj = map_spicy_error(self.inner.tick(index, inc))?;
        spicy_to_py(py, obj)
    }

    /// Set the tick counter at `index` to an absolute `value` and return it.
    #[pyo3(signature = (index=0, value=0))]
    fn set_tick_count(&self, py: Python<'_>, index: usize, value: i64) -> PyResult<Py<PyAny>> {
        self.check_fork()?;
        let obj = map_spicy_error(self.inner.set_tick_count(index, value))?;
        spicy_to_py(py, obj)
    }

    /// Return `True` if lazy evaluation mode is enabled.
    fn is_lazy_mode(&self) -> bool {
        let _ = self.check_fork();
        self.inner.is_lazy_mode()
    }

    /// Return `True` if the engine uses Chili syntax (not Pepper).
    fn is_repl_use_chili_syntax(&self) -> bool {
        let _ = self.check_fork();
        self.inner.is_repl_use_chili_syntax()
    }

    /// Call a registered engine function with exactly its remaining argument count.
    fn fn_call(&self, py: Python<'_>, func: &str, args: Bound<'_, PyList>) -> PyResult<Py<PyAny>> {
        self.check_fork()?;
        let args = args
            .iter()
            .map(|a| spicy_from_py_bound(&a))
            .collect::<Result<Vec<SpicyObj>, PyErr>>()?;
        let args = args.iter().collect::<Vec<&SpicyObj>>();
        let obj = py.detach(move || {
            map_spicy_error(guard_eval("Python fn_call", || {
                self.inner.fn_call_exact(func, &args)
            }))
        });
        spicy_to_py(py, obj?)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (batches, hdb_path, table, partition, row_group_rows, overwrite=false, compression=None))]
    fn write_partition_batches(
        &self,
        py: Python<'_>,
        batches: Bound<'_, PyAny>,
        hdb_path: &str,
        table: &str,
        partition: Bound<'_, PyAny>,
        row_group_rows: usize,
        overwrite: bool,
        compression: Option<&str>,
    ) -> PyResult<u64> {
        self.check_fork()?;
        let partition = spicy_from_py_bound(&partition)?;
        let batches = batches.try_iter()?;
        let mut writer = py.detach(|| {
            map_spicy_error(OrderedPartitionWriter::new(
                hdb_path,
                &partition,
                table,
                row_group_rows,
                overwrite,
                compression,
            ))
        })?;
        for batch in batches {
            let batch = batch?.extract::<PyDataFrame>()?;
            py.detach(|| map_spicy_error(writer.write_batch(batch.into())))?;
        }
        py.detach(move || map_spicy_error(writer.finish()))
    }

    /// Send `query` on handle `h`: sync when `h > 0`, async when `h < 0`.
    fn execute(&self, py: Python<'_>, h: i64, query: Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.check_fork()?;
        let query = spicy_from_py_bound(&query)?;
        let obj = py.detach(move || map_spicy_error(self.inner.execute(&h, &query)));
        spicy_to_py(py, obj?)
    }

    /// Load a partitioned database from the given directory.
    ///
    /// The GIL is released around `EngineState::load_par_df` so concurrent
    /// Python callers don't serialize on it. `EngineState` is `Send + Sync`;
    /// the only shared-state access during the call is a bounded
    /// `par_df.write()` window during Phase 2 extend.
    fn load_par_df(&self, py: Python<'_>, hdb_path: &str) -> PyResult<()> {
        self.check_fork()?;
        let path = hdb_path.to_owned();
        py.detach(move || map_spicy_error(self.inner.load_par_df(&path)))?;
        Ok(())
    }

    /// Remove all loaded partitioned DataFrames from memory.
    ///
    /// GIL released for the same reason as `load_par_df`; both methods
    /// hold the same `par_df.write()` lock.
    fn clear_par_df(&self, py: Python<'_>) -> PyResult<()> {
        self.check_fork()?;
        py.detach(move || map_spicy_error(self.inner.clear_par_df()))?;
        Ok(())
    }

    /// Return the number of partitioned tables currently loaded.
    fn table_count(&self) -> PyResult<usize> {
        self.check_fork()?;
        Ok(self.inner.par_df_count())
    }

    /// Schedule a registered pepper function to fire at `start_time` on
    /// the chili scheduler thread.
    ///
    /// Thin PyO3 binding around `.job.addAtTime`. Callers who prefer chili
    /// to own the timer thread can use this instead of Python-side timers.
    ///
    /// Parameters
    /// ----------
    /// fn_name : str
    ///     Name of a pepper function in the engine's global namespace.
    ///     The scheduler will look it up by name at fire time, so the
    ///     function must exist when the timer fires.
    /// start_time : datetime.datetime
    ///     When to fire. Coerced via `spicy_from_py_bound` →
    ///     `SpicyObj::Timestamp` (nanoseconds since UNIX epoch).
    /// description : str | None
    ///     Free-text label, surfaced in the job-list output. Defaults to "".
    ///
    /// Returns
    /// -------
    /// int
    ///     Job ID. Pass to `cancel_job` to revoke.
    fn add_at_time(
        &self,
        py: Python<'_>,
        fn_name: &str,
        start_time: Bound<'_, PyAny>,
        description: Option<&str>,
    ) -> PyResult<i64> {
        self.check_fork()?;
        // The chili job scheduler compares jobs' next_run_time against
        // `job::get_local_now_ns()`, which is local-wall-clock nanoseconds
        // interpreted as UTC ns (i.e., UTC_ns + local_offset_seconds * 1e9).
        // `spicy_from_py_bound` extracts tz-aware Python datetimes as
        // `DateTime<Utc>` → real UTC ns. The two are off by the local-UTC
        // offset, so without this conversion the scheduler would never see
        // `now >= start_time` for any reasonable target time in a non-UTC
        // host timezone. Add the local offset here so the scheduler's
        // comparison lands at the correct wall-clock instant.
        let ts_obj = spicy_from_py_bound(&start_time)?;
        let ts_obj = match ts_obj {
            SpicyObj::Timestamp(utc_ns) => {
                // The offset in force at the target instant, not now: the
                // scheduler reads the clock with the offset of the moment it
                // fires, so across a daylight-saving change "now" is an hour off.
                let local_offset_sec = chrono::TimeZone::timestamp_nanos(&chrono::Local, utc_ns)
                    .offset()
                    .local_minus_utc() as i64;
                SpicyObj::Timestamp(
                    utc_ns
                        .checked_add(local_offset_sec * 1_000_000_000)
                        .ok_or_else(|| {
                            PyOverflowError::new_err("local timestamp out of nanosecond range")
                        })?,
                )
            }
            other => other,
        };
        let name_obj = SpicyObj::Symbol(fn_name.to_owned());
        let desc_obj = SpicyObj::Symbol(description.unwrap_or("").to_owned());
        let args: Vec<&SpicyObj> = vec![&name_obj, &ts_obj, &desc_obj];
        let result =
            py.detach(move || map_spicy_error(self.inner.fn_call(".job.addAtTime", &args)));
        match result? {
            SpicyObj::I64(id) => Ok(id),
            other => Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "add_at_time: expected i64 job id, got {}",
                other.get_type_name()
            ))),
        }
    }

    /// Start a TCP listener on `port` in a background thread.
    ///
    /// Binds synchronously and raises on failure; the accept loop runs in the
    /// background after a successful bind. Call [`stop_tcp_listener`] or
    /// [`shutdown`] to release the port.
    #[pyo3(signature = (port, remote=false, users=vec![]))]
    fn start_tcp_listener(&self, port: i32, remote: bool, users: Vec<String>) -> PyResult<()> {
        self.check_fork()?;
        let listener = map_spicy_error(EngineState::bind_tcp_listener(port, remote))?;
        map_spicy_error(self.inner.install_tcp_listener(listener, users))?;
        Ok(())
    }

    /// Stop the TCP accept loop and release the listen port. Idempotent.
    fn stop_tcp_listener(&self) -> PyResult<()> {
        self.check_fork()?;
        self.inner.stop_tcp_listener();
        Ok(())
    }

    /// Return a DataFrame listing all active handles.
    fn list_handle(&self) -> PyResult<PyDataFrame> {
        self.check_fork()?;
        let df = map_spicy_error(self.inner.list_handle())?;
        let pydf = PyDataFrame(df);
        Ok(pydf)
    }

    /// Return the polars query plan as a string, without executing the query.
    ///
    /// Spins up a temporary lazy-mode pepper engine, loads the HDB, evaluates
    /// the query to a `LazyFrame`, and returns its `describe_plan()`. Useful
    /// for query-tuning workflows. The current engine is unaffected.
    fn query_plan(&self, py: Python<'_>, query: &str, hdb_path: &str) -> PyResult<String> {
        self.check_fork()?;
        let query = query.to_owned();
        let hdb_path = hdb_path.to_owned();
        py.detach(move || -> Result<String, String> {
            let plan_state = EngineState::new(false, true, true);
            plan_state.register_fn(&LOG_FN);
            plan_state.register_fn(&BUILT_IN_FN);
            plan_state
                .load_par_df(&hdb_path)
                .map_err(|e| e.to_string())?;
            let query_obj = SpicyObj::String(query);
            let mut stack = Stack::new(None, 0, 0, "");
            let source = "plan.pep";
            let obj = plan_state
                .eval(&mut stack, &query_obj, source)
                .map_err(|e| e.to_string())?;
            match unwrap_return(obj) {
                SpicyObj::LazyFrame(lf) => lf.describe_plan().map_err(|e| e.to_string()),
                SpicyObj::DataFrame(_) => Err(
                    "query collected eagerly — lazy plan not available for this query shape".into(),
                ),
                other => Err(format!(
                    "query returned {}, expected LazyFrame",
                    other.get_type_name()
                )),
            }
        })
        .map_err(PyRuntimeError::new_err)
    }
}

/// PyO3 module entry point — registers the `EngineState` class and
/// all custom exception types.
#[pymodule]
fn engine_state(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ChiliError", m.py().get_type::<ChiliError>())?;
    m.add("ChiliParseError", m.py().get_type::<ChiliParseError>())?;
    m.add("ChiliEvalError", m.py().get_type::<ChiliEvalError>())?;
    m.add("PartitionError", m.py().get_type::<PartitionError>())?;
    m.add("TypeMismatchError", m.py().get_type::<TypeMismatchError>())?;
    m.add("NameError", m.py().get_type::<NameError>())?;
    m.add(
        "SerializationError",
        m.py().get_type::<SerializationError>(),
    )?;
    m.add_class::<PyEngineState>()?;
    Ok(())
}

#[cfg(test)]
#[test]
fn python_eval_and_fn_call_translate_engine_panics() {
    Python::initialize();
    Python::attach(|py| {
        let mut state = EngineState::initialize();
        state.enable_pepper();
        let function = chili_core::Func::new_built_in_fn(
            Some(Box::new(|_| panic!("test evaluation panic"))),
            1,
            "panic_for_test",
            &["arg"],
        );
        state
            .set_var("panic_for_test", SpicyObj::Fn(function))
            .unwrap();
        let engine = PyEngineState {
            inner: Arc::new(state),
            init_pid: process::id(),
        };
        let errors = [
            engine
                .eval(py, "panic_for_test[1]", "panic.pep")
                .unwrap_err(),
            engine
                .fn_call(py, "panic_for_test", PyList::new(py, [1]).unwrap())
                .unwrap_err(),
        ];
        for err in errors {
            assert!(err.is_instance_of::<ChiliEvalError>(py), "{err}");
            assert!(
                err.to_string()
                    .contains("eval panicked: test evaluation panic")
            );
        }
        let result = engine.eval(py, "42", "panic.pep").unwrap();
        assert_eq!(result.bind(py).extract::<i64>().unwrap(), 42);
    });
}
