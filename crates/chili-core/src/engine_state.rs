use std::{
    collections::HashMap,
    env,
    fmt::Display,
    fs::{self, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    net::{TcpListener, TcpStream},
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process,
    sync::{Arc, LazyLock, Weak},
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use lru::LruCache;
use parking_lot::{Mutex, RwLock};

use chili_parser::Language;
use indexmap::IndexMap;
use indicatif::{ProgressBar, ProgressStyle};
use log::{debug, error, info, warn};
use polars::{
    frame::DataFrame,
    io::SerReader,
    io::parquet::read::ParquetReader,
    prelude::{
        ArrowDataType, ArrowField, Column, DataType, IntoColumn, IntoLazy, NamedFrom, NamedFromOwned,
        TimeUnit, col, lit,
    },
    series::Series,
};
use polars_arrow::{
    array::{Int64Array, ListArray},
    offset::OffsetsBuffer,
};
use rayon::prelude::*;

use crate::{
    Stack,
    authinfo::AuthInfo,
    broker::BROKER_FN,
    eval::{eval_by_node, eval_call, eval_fn_call, eval_op},
    io::IO_FN,
    job::{self, Job},
    obj::SpicyObj,
    par_df::{DFType, PartitionedDataFrame},
    parse, read_chili_ipc_msg, serde6, serde9,
    side_effect_fn::SIDE_EFFECT_FN,
    utils::{
        self, MessageType, connect_with_timeout, convert_list_to_df, read_q_msg,
        read_q_table_name, send_auth, unpack_socket,
    },
};

use crate::{
    ast_node::AstNode,
    errors::{SpicyError, SpicyResult},
    func::Func,
};

pub trait ReadWrite: Read + Write + Send + Sync {}

impl<T: Read + Write + Send + Sync> ReadWrite for T {}

/// Per-handle writer + `conn_type` under one mutex.
///
/// `conn_type` lives here so concurrent `sync` callers see New→Sequence under the
/// same lock that serializes I/O — without re-entering the handle-map RwLock
/// (which deadlocks with `fsync_handle` / `close_handle`).
pub struct HandleWriter {
    /// Complete sequence records appended, independent of application tick slots.
    pub message_count: i64,
    pub stream: Box<dyn ReadWrite>,
    pub conn_type: ConnType,
}

pub struct Handle {
    /// Per-handle I/O lock: blocking reads/writes run here, not under the global
    /// handle map lock. Do not hold both locks at once.
    pub rw: Option<Arc<Mutex<HandleWriter>>>,
    pub socket: String,
    pub uri: String,
    pub is_local: bool,
    pub ipc_type: IpcType,
    /// Mirror of [`HandleWriter::conn_type`] / TCP role for map-level checks.
    /// Sequence writers must treat the value under `rw` as authoritative.
    pub conn_type: ConnType,
    pub on_disconnected: Option<String>,
    /// Extra `TcpStream` dup used to `shutdown(Both)` incoming connections on disconnect.
    pub shutdown_handle: Option<std::net::TcpStream>,
    /// Bounded outbound queue when subscriber queue shedding is enabled.
    pub queued: Option<QueuedWriter>,
    /// Subscriber-side hold buffer (Subscribing handles started with
    /// `.handle.holding`): Async frames read while `holding` are parked here
    /// instead of evaluated, so a log replay can finish first and the boot
    /// backlog sits in this process rather than in the publisher's queue.
    pub hold: Option<Arc<Mutex<HoldState>>>,
    /// Unique per registration, including reconnects at the same number.
    pub conn_id: u64,
    /// Keeps the number reserved while a reader, callback, or teardown uses it.
    slot: Arc<()>,
    /// Inbound handles can be recycled after disconnect; outgoing handles can reconnect.
    inbound: bool,
}

pub(crate) struct RegisteredHandle {
    pub(crate) number: i64,
    pub(crate) conn_id: u64,
    _slot: Arc<()>,
}

/// See [`Handle::hold`]. The reader thread and [`EngineState::release_held`]
/// serialize on the mutex, so frames are applied in arrival order exactly once.
pub struct HoldState {
    pub holding: bool,
    pub frames: Vec<SpicyObj>,
}

/// Unbounded outbound channel and dedicated writer thread for a Publishing
/// subscriber (kdb+ `.z.W` shape). Bounds are policy, applied by
/// [`EngineState::queue_over_bound`] after each enqueue: frames
/// (`subscriber_queue_max`), bytes (`subscriber_queue_max_bytes`), and a grace
/// window (`subscriber_queue_grace_ms`) the queue must stay over a bound before
/// the subscriber is shed.
#[derive(Clone)]
pub struct QueuedWriter {
    /// Unbounded sender; one whole message per item.
    pub sender: std::sync::mpsc::Sender<Outbound>,
    /// Set by the writer thread on write error, or by the engine when shedding.
    pub disconnected: Arc<std::sync::atomic::AtomicBool>,
    /// Frames enqueued but not yet written; incremented on send, decremented in the writer thread.
    pub depth: Arc<std::sync::atomic::AtomicI64>,
    /// Serialized bytes enqueued but not yet written.
    pub bytes: Arc<std::sync::atomic::AtomicI64>,
    /// Unix millis when the queue first went over a bound; `0` when under.
    pub over_since_ms: Arc<std::sync::atomic::AtomicI64>,
}

/// One outbound message for a connection's single serialized write path.
/// Replies written by the connection thread and Async frames written by
/// `publish` share a socket, so both go through the same writer (the handle's
/// `rw` mutex, or the queued writer thread) and can never interleave.
pub enum Outbound {
    /// serde9 chunks, framed with a chili IPC header of the given type.
    Chili(Vec<Vec<u8>>, MessageType),
    /// Bytes that already carry their own framing (q replies, error frames).
    Raw(Vec<u8>),
}

impl Outbound {
    fn byte_len(&self) -> usize {
        match self {
            Outbound::Chili(chunks, _) => chunks.iter().map(Vec::len).sum(),
            Outbound::Raw(bytes) => bytes.len(),
        }
    }

    fn write_to(&self, stream: &mut dyn ReadWrite) -> std::io::Result<()> {
        match self {
            Outbound::Chili(chunks, t) => crate::write_chili_ipc_msg(stream, chunks, *t),
            Outbound::Raw(bytes) => stream.write_all(bytes),
        }
    }
}

/// Why [`EngineState::write_reply`] did not write.
pub enum ReplyError {
    /// The handle has no engine-side writer (not in the map, or a Subscribing
    /// handle whose reader thread owns the socket): the caller is the only
    /// writer and may use its own stream. The message is handed back.
    NoWriter(Outbound),
    Io(std::io::Error),
}

enum WriteTarget {
    Direct(Arc<Mutex<HandleWriter>>),
    Queued(QueuedWriter),
}

/// Outcome of resolving a subscriber handle to a write target.
enum TargetLookup {
    Ready(u64, WriteTarget),
    /// Handle marked disconnected: skip silently (entry is cleaned up elsewhere).
    Disconnected,
    /// Handle unusable: shed it.
    Failed(u64),
    /// Handle no longer in the map: remove the topic entry.
    Stale,
}

/// Per-handle row filter: only rows where `column` is in `values` are sent.
/// `key` deduplicates identical filters for serialization.
#[derive(Clone, Debug)]
pub struct SubFilter {
    pub column: String,
    pub values: std::collections::HashSet<String>,
    key: String,
}

impl SubFilter {
    pub fn new(column: String, mut values: Vec<String>) -> Self {
        values.sort();
        values.dedup();
        let key = format!("{}\u{0}{}", column, values.join("\u{1}"));
        Self {
            column,
            values: values.into_iter().collect(),
            key,
        }
    }
}

/// Topic subscriber: handle plus optional row filter (`None` = whole frame).
///
/// `live` is false from `.broker.subscribe` until the subscribe sync Response
/// has been written — otherwise `publish`/`lpt` can interleave Async frames
/// into the handshake (wire tear). Direct `add_subscriber` (tests / tooling)
/// registers live immediately.
#[derive(Clone, Debug)]
pub struct Subscriber {
    pub handle: i64,
    pub filter: Option<SubFilter>,
    pub live: bool,
}

/// LRU cache size for parsed AST trees. 256 entries × ~1 KB per AST is
/// well under 1 MB total memory budget. mdata's gateway sends a small
/// number of distinct query shapes per (path, source) pair, so this is
/// more than enough headroom for the steady-state hit rate to converge
/// near 100%.
const PARSE_CACHE_CAPACITY: usize = 256;

/// Tick indices below FIRST_HANDLE_NUM are reserved for application counters.
const FIRST_HANDLE_NUM: usize = 4;
const MAX_HANDLE_NUM: usize = 1024;

enum ImportStatus {
    Loading(thread::ThreadId),
    Loaded,
}

/// Failed imports (including unwinding panics) must remain retryable.
struct ImportGuard<'a> {
    imports: &'a Mutex<HashMap<usize, ImportStatus>>,
    source_id: usize,
    succeeded: bool,
}

impl Drop for ImportGuard<'_> {
    fn drop(&mut self) {
        let mut imports = self.imports.lock();
        if self.succeeded {
            imports.insert(self.source_id, ImportStatus::Loaded);
        } else {
            imports.remove(&self.source_id);
        }
    }
}

#[derive(Default)]
struct StopSignal {
    stopped: Mutex<bool>,
    changed: parking_lot::Condvar,
}

impl StopSignal {
    fn wait(&self, timeout: Duration) -> bool {
        let mut stopped = self.stopped.lock();
        if !*stopped {
            self.changed.wait_for(&mut stopped, timeout);
        }
        *stopped
    }
}

struct Worker {
    signal: Arc<StopSignal>,
    handle: Option<thread::JoinHandle<()>>,
}

impl Worker {
    fn spawn(
        name: &str,
        run: impl FnOnce(Arc<StopSignal>) + Send + 'static,
    ) -> std::io::Result<Self> {
        let signal = Arc::new(StopSignal::default());
        let worker = signal.clone();
        let handle = thread::Builder::new()
            .name(name.into())
            .spawn(move || run(worker))?;
        Ok(Self {
            signal,
            handle: Some(handle),
        })
    }

    fn stop(&self) {
        *self.signal.stopped.lock() = true;
        self.signal.changed.notify_all();
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.stop();
        if let Some(handle) = self.handle.take()
            && handle.thread().id() != thread::current().id()
        {
            let _ = handle.join();
        }
    }
}

pub struct EngineState {
    debug: bool,
    vars: Arc<RwLock<crate::variables::Variables>>,
    auto_compaction: crate::auto_compaction::AutoCompaction,
    par_df: RwLock<HashMap<String, PartitionedDataFrame>>,
    source: RwLock<indexmap::IndexSet<(String, String)>>,
    /// Import state keyed by stable source ID, separate from diagnostic sources.
    imports: Mutex<HashMap<usize, ImportStatus>>,
    // handle number, rw, is_local, version, ipc type
    handle: RwLock<IndexMap<i64, Handle>>,
    tick_count: RwLock<Vec<i64>>,
    job: RwLock<IndexMap<i64, Job>>,
    topic_map: RwLock<HashMap<String, Vec<Subscriber>>>,
    arc_self: RwLock<Weak<Self>>,
    /// Bounded cache keyed by both language path and source text.
    #[allow(clippy::type_complexity)]
    parse_cache: Mutex<LruCache<(String, String), Arc<Vec<AstNode>>>>,
    user: String,
    lazy_mode: bool,
    repl_lang: Language,
    /// Job scheduler polling interval in milliseconds. 0 means disabled.
    interval: u64,
    /// Memory limit in MB. 0.0 means unlimited.
    memory_limit: f64,
    /// Optional name of a function `(user; handle; query) -> query'` run on
    /// inbound IPC requests before evaluation. Its return value replaces the
    /// query; a hook error denies the request. `None` skips the hook. Only IPC
    /// conn handlers consult this — local/REPL eval does not.
    pre_eval_hook: RwLock<Option<String>>,
    /// Optional name of a function `(user; handle; query; result; error)` fired
    /// after inbound IPC evaluation for audit logging. Hook errors are logged
    /// and ignored. `None` skips the hook. Only IPC conn handlers consult this.
    post_eval_hook: RwLock<Option<String>>,
    /// Optional name of a function `(user; handle)` fired when an inbound IPC
    /// conn handler starts. Hook errors are logged and ignored.
    on_conn_open_hook: RwLock<Option<String>>,
    /// Optional name of a function `(user; handle)` fired when an inbound IPC
    /// conn handler exits. Hook errors are logged and ignored.
    on_conn_close_hook: RwLock<Option<String>>,
    /// Optional name of a function `(index; error; bytes)` fired when a tplog /
    /// apply-path frame fails deserialize or apply. Hook errors are logged and
    /// ignored. When set, replay continues past bad frames (TorQ `.u.badmsg`
    /// style); when unset, corrupt deserialize still continues but apply
    /// failures during eval-replay still return `Err`.
    on_bad_msg_hook: RwLock<Option<String>>,
    /// When true, a scheduled job that errors on fire is deactivated instead of
    /// rescheduling. Default false preserves log-and-keep-firing behaviour.
    jobs_deactivate_on_error: RwLock<bool>,
    /// Outbound queue mode / frame bound per Publishing subscriber:
    /// `< 0` direct blocking write on the publishing thread (legacy);
    /// `0` queued with no frame bound (default); `> 0` queued, shed above n frames.
    subscriber_queue_max: std::sync::atomic::AtomicI64,
    /// Byte bound on a Publishing subscriber's queue; `0` = none.
    subscriber_queue_max_bytes: std::sync::atomic::AtomicI64,
    /// How long a queue must stay over a bound before its subscriber is shed;
    /// `0` = shed at the first breach.
    subscriber_queue_grace_ms: std::sync::atomic::AtomicI64,
    /// Wall-clock limit for inbound IPC eval (`0` = disabled).
    eval_timeout_ms: std::sync::atomic::AtomicI64,
    tcp_listener: Mutex<Option<Worker>>,
    scheduler: Mutex<Option<Worker>>,
    memory_monitor: Mutex<Option<Worker>>,
    /// Serializes `lpt` (log-write + publish + tick) so tickerplant fan-in
    /// keeps log order, broadcast order, and `tick[0]` in lockstep.
    lpt_lock: Mutex<()>,
    /// Serialized frames published to a handle whose subscriptions are still
    /// pending (subscribe sync Response not yet written), in publish order.
    /// Drained by [`activate_subscribers`] before the handle goes live.
    /// Only touched while holding the `topic_map` write guard
    /// (lock order: `topic_map → pending_frames`).
    pending_frames: Mutex<HashMap<i64, Vec<Vec<Vec<u8>>>>>,
    /// Source of [`Handle::conn_id`].
    next_conn_id: std::sync::atomic::AtomicU64,
    /// Numbers can stay reserved after `.handle.close` removes their map entry.
    /// Registration locks `handle` before `handle_slots`.
    handle_slots: Mutex<Vec<Weak<()>>>,
}

impl Default for EngineState {
    fn default() -> Self {
        Self::initialize()
    }
}

trait FormatFn {
    fn format_call(&self, fn_name: &str, params: &[String]) -> String;
}

impl FormatFn for Language {
    fn format_call(&self, fn_name: &str, params: &[String]) -> String {
        match self {
            Language::Chili => format!("{}({})", fn_name, params.join(", ")),
            Language::Pepper => format!("{}[{}]", fn_name, params.join("; ")),
        }
    }
}

impl EngineState {
    pub fn initialize() -> Self {
        unsafe {
            env::set_var("POLARS_FMT_TABLE_DATAFRAME_SHAPE_BELOW", "1");
            env::set_var("POLARS_FMT_MAX_ROWS", "50");
            env::set_var("POLARS_FMT_MAX_COLS", "16");
        };
        let source = indexmap::IndexSet::from([("".to_owned(), "".to_owned())]);
        let mut vars = HashMap::new();
        for (k, v) in SIDE_EFFECT_FN.iter() {
            vars.insert(k.to_owned(), SpicyObj::Fn(v.clone()));
        }
        for (k, v) in IO_FN.iter() {
            vars.insert(k.to_owned(), SpicyObj::Fn(v.clone()));
        }
        for (k, v) in BROKER_FN.iter() {
            vars.insert(k.to_owned(), SpicyObj::Fn(v.clone()));
        }
        Self {
            vars: Arc::new(RwLock::new(vars.into())),
            auto_compaction: crate::auto_compaction::AutoCompaction::default(),
            par_df: RwLock::new(HashMap::new()),
            source: RwLock::new(source),
            imports: Mutex::new(HashMap::new()),
            handle: RwLock::new(IndexMap::new()),
            tick_count: RwLock::new(vec![0i64; MAX_HANDLE_NUM]),
            job: RwLock::new(IndexMap::new()),
            topic_map: RwLock::new(HashMap::new()),
            arc_self: RwLock::new(Weak::new()),
            parse_cache: Mutex::new(LruCache::new(
                NonZeroUsize::new(PARSE_CACHE_CAPACITY).unwrap(),
            )),
            debug: false,
            user: whoami::username().unwrap_or_default(),
            lazy_mode: false,
            repl_lang: Language::Chili,
            interval: 0,
            memory_limit: 0.0,
            pre_eval_hook: RwLock::new(None),
            post_eval_hook: RwLock::new(None),
            on_conn_open_hook: RwLock::new(None),
            on_conn_close_hook: RwLock::new(None),
            on_bad_msg_hook: RwLock::new(None),
            jobs_deactivate_on_error: RwLock::new(false),
            subscriber_queue_max: std::sync::atomic::AtomicI64::new(0),
            subscriber_queue_max_bytes: std::sync::atomic::AtomicI64::new(0),
            subscriber_queue_grace_ms: std::sync::atomic::AtomicI64::new(0),
            eval_timeout_ms: std::sync::atomic::AtomicI64::new(0),
            tcp_listener: Mutex::new(None),
            scheduler: Mutex::new(None),
            memory_monitor: Mutex::new(None),
            lpt_lock: Mutex::new(()),
            pending_frames: Mutex::new(HashMap::new()),
            next_conn_id: std::sync::atomic::AtomicU64::new(1),
            handle_slots: Mutex::new(vec![Weak::new(); MAX_HANDLE_NUM]),
        }
    }

    pub fn enable_pepper(&mut self) {
        self.repl_lang = Language::Pepper;
    }

    pub fn is_repl_use_chili_syntax(&self) -> bool {
        self.repl_lang == Language::Chili
    }

    pub fn is_lazy_mode(&self) -> bool {
        self.lazy_mode
    }

    pub fn new(debug: bool, lazy: bool, enable_pepper: bool) -> Self {
        let mut state = Self::initialize();
        state.debug = debug;
        state.lazy_mode = lazy;
        if enable_pepper {
            state.enable_pepper();
        }
        state
    }

    pub fn set_interval(&mut self, interval: u64) {
        self.interval = interval;
    }

    pub fn get_interval(&self) -> u64 {
        self.interval
    }

    pub fn set_memory_limit(&mut self, memory_limit: f64) {
        self.memory_limit = if memory_limit > 0.0 && memory_limit < 1024.0 {
            info!(
                "memory limit {:>6.2} MB is below minimum 1024 MB, rounding up to 1024 MB",
                memory_limit
            );
            1024.0
        } else {
            memory_limit
        };
    }

    pub fn get_memory_limit(&self) -> f64 {
        self.memory_limit
    }

    pub fn register_fn(&self, map: &LazyLock<HashMap<String, Func>>) {
        let mut vars = self.vars.write();
        map.iter().for_each(|(k, v)| {
            vars.insert(k.to_owned(), SpicyObj::Fn(v.clone()));
        });
    }

    pub fn set_arc_self(&self, arc: Arc<Self>) -> SpicyResult<()> {
        let mut arc_self = self.arc_self.write();
        *arc_self = Arc::downgrade(&arc);
        Ok(())
    }

    /// Stop background workers and the TCP listener and close all IPC handles.
    ///
    /// After this returns the listen port is released and the engine no longer
    /// accepts or serves connections. Idempotent.
    pub fn shutdown(&self) {
        let mut scheduler = self.scheduler.lock();
        if let Some(worker) = scheduler.as_ref() {
            worker.stop();
        }
        self.memory_monitor.lock().take();
        self.stop_tcp_listener();
        // Interrupt pending socket I/O before waiting for a running job.
        self.disconnect_all_handles();
        scheduler.take();
        self.auto_compaction.shutdown();
    }

    /// Close the TCP listener and stop the accept loop. Idempotent.
    ///
    /// Does not clear engine vars or tear down non-listener state. Existing
    /// connections are left alone — use [`shutdown`] to drop those too.
    pub fn stop_tcp_listener(&self) {
        // Serialize replacement through the join. Each loop owns its socket.
        let mut listener = self.tcp_listener.lock();
        drop(listener.take());
    }

    /// Force-close every handle (shutdown streams, clear the map). Idempotent.
    pub fn disconnect_all_handles(&self) {
        let removed = {
            let mut handles = self.handle.write();
            for (_, hd) in handles.iter_mut() {
                Self::shutdown_handle_io(hd);
            }
            std::mem::take(&mut *handles)
        };
        // Numbers start over after this: no subscription may outlive its handle.
        let mut topics = self.topic_map.write();
        topics.clear();
        self.pending_frames.lock().clear();
        drop(removed);
    }

    pub fn get_displayed_vars(&self) -> SpicyResult<HashMap<String, String>> {
        let mut vars = HashMap::new();
        for (key, obj) in self.vars.read().iter() {
            if obj.is_fn() {
                let func = obj.fn_().unwrap();
                if func.arg_num == func.params.len() {
                    vars.insert(
                        key.to_string(),
                        self.repl_lang.format_call(key, &func.params),
                    );
                }
            } else {
                vars.insert(key.to_string(), obj.to_short_string());
            }
        }
        Ok(vars)
    }

    pub fn get_var(&self, id: &str) -> Result<SpicyObj, SpicyError> {
        let vars = self.vars.read();
        match vars.get(id) {
            Some(obj) => Ok(obj.clone()),
            None => Err(SpicyError::NameErr(id.to_owned())),
        }
    }

    pub fn has_var(&self, id: &str) -> Result<bool, SpicyError> {
        let vars = self.vars.read();
        Ok(vars.contains_key(id))
    }

    pub fn set_var(&self, id: &str, args: SpicyObj) -> SpicyResult<()> {
        let mut vars = self.vars.write();
        vars.insert(id.to_owned(), args);
        Ok(())
    }

    pub fn del_var(&self, id: &str) -> SpicyResult<SpicyObj> {
        let mut vars = self.vars.write();
        Ok(vars.remove(id).unwrap_or(SpicyObj::Null))
    }

    /// Register or clear the pre-eval hook name.
    pub fn set_pre_eval_hook(&self, name: Option<String>) {
        *self.pre_eval_hook.write() = name.filter(|n| !n.is_empty());
    }

    /// Return the registered pre-eval hook name, if any.
    pub fn get_pre_eval_hook(&self) -> Option<String> {
        self.pre_eval_hook.read().clone()
    }

    /// Register or clear the post-eval hook name.
    pub fn set_post_eval_hook(&self, name: Option<String>) {
        *self.post_eval_hook.write() = name.filter(|n| !n.is_empty());
    }

    /// Return the registered post-eval hook name, if any.
    pub fn get_post_eval_hook(&self) -> Option<String> {
        self.post_eval_hook.read().clone()
    }

    /// Register or clear the inbound IPC conn-open hook name.
    pub fn set_on_conn_open_hook(&self, name: Option<String>) {
        *self.on_conn_open_hook.write() = name.filter(|n| !n.is_empty());
    }

    pub fn get_on_conn_open_hook(&self) -> Option<String> {
        self.on_conn_open_hook.read().clone()
    }

    /// Register or clear the inbound IPC conn-close hook name.
    pub fn set_on_conn_close_hook(&self, name: Option<String>) {
        *self.on_conn_close_hook.write() = name.filter(|n| !n.is_empty());
    }

    pub fn get_on_conn_close_hook(&self) -> Option<String> {
        self.on_conn_close_hook.read().clone()
    }

    /// Register or clear the bad-message hook name.
    ///
    /// Invoked as `name(index; error; bytes)` when a frame fails deserialize or
    /// apply during tplog replay (and optionally on live IPC read errors).
    /// `bytes` is a u8 series of the offending payload when available, else Null.
    /// Hook errors are logged and ignored.
    pub fn set_on_bad_msg_hook(&self, name: Option<String>) {
        *self.on_bad_msg_hook.write() = name.filter(|n| !n.is_empty());
    }

    pub fn get_on_bad_msg_hook(&self) -> Option<String> {
        self.on_bad_msg_hook.read().clone()
    }

    /// Fire the post-eval hook for audit logging; errors are logged and ignored.
    fn fire_post_eval_hook(
        &self,
        stack: &mut Stack,
        query: &SpicyObj,
        result: &SpicyResult<SpicyObj>,
        src: &str,
    ) {
        let hook = self.post_eval_hook.read().clone();
        let Some(name) = hook else {
            return;
        };
        let f = match self.get_var(&name) {
            Ok(f) if matches!(f, SpicyObj::Fn(_)) => f,
            Ok(_) => {
                warn!("post-eval hook '{}' is not a function; skipping", name);
                return;
            }
            Err(_) => {
                warn!("post-eval hook '{}' is not defined; skipping", name);
                return;
            }
        };
        let user_obj = SpicyObj::Symbol(stack.user.clone());
        let handle_obj = SpicyObj::I64(stack.h);
        let (result_obj, error_obj) = match result {
            Ok(v) => (v.clone(), SpicyObj::Null),
            Err(e) => (SpicyObj::Null, SpicyObj::Symbol(e.to_string())),
        };
        let args: Vec<&SpicyObj> = vec![&user_obj, &handle_obj, query, &result_obj, &error_obj];
        if let Err(e) = crate::eval::eval_call(self, stack, &f, &args, &None, src) {
            warn!("post-eval hook '{}' failed (ignored): {}", name, e);
        }
    }

    /// Fire the conn-open hook when an inbound IPC reader starts.
    pub fn fire_on_conn_open_hook(&self, user: &str, handle: i64) {
        self.fire_conn_lifecycle_hook(&self.on_conn_open_hook, "conn-open", user, handle);
    }

    /// Fire the conn-close hook when an inbound IPC reader exits.
    pub fn fire_on_conn_close_hook(&self, user: &str, handle: i64) {
        self.fire_conn_lifecycle_hook(&self.on_conn_close_hook, "conn-close", user, handle);
    }

    /// Fire the bad-message hook. Returns true if a hook was registered (caller
    /// may treat this as "continue after apply failure").
    pub fn fire_on_bad_msg_hook(&self, index: i64, error: &str, bytes: Option<&[u8]>) -> bool {
        let hook = self.on_bad_msg_hook.read().clone();
        let Some(name) = hook else {
            return false;
        };
        let f = match self.get_var(&name) {
            Ok(f) if matches!(f, SpicyObj::Fn(_)) => f,
            Ok(_) => {
                warn!("bad-msg hook '{}' is not a function; skipping", name);
                return true;
            }
            Err(_) => {
                warn!("bad-msg hook '{}' is not defined; skipping", name);
                return true;
            }
        };
        let index_obj = SpicyObj::I64(index);
        let error_obj = SpicyObj::Symbol(error.to_owned());
        let bytes_obj = match bytes {
            Some(b) => SpicyObj::Series(Series::new("bytes".into(), b)),
            None => SpicyObj::Null,
        };
        let args: Vec<&SpicyObj> = vec![&index_obj, &error_obj, &bytes_obj];
        let mut stack = Stack::new(None, 0, 0, "");
        if let Err(e) = crate::eval::eval_call(self, &mut stack, &f, &args, &None, "") {
            warn!("bad-msg hook '{}' failed (ignored): {}", name, e);
        }
        true
    }

    fn fire_conn_lifecycle_hook(
        &self,
        hook_slot: &RwLock<Option<String>>,
        label: &str,
        user: &str,
        handle: i64,
    ) {
        let hook = hook_slot.read().clone();
        let Some(name) = hook else {
            return;
        };
        let f = match self.get_var(&name) {
            Ok(f) if matches!(f, SpicyObj::Fn(_)) => f,
            Ok(_) => {
                warn!("{} hook '{}' is not a function; skipping", label, name);
                return;
            }
            Err(_) => {
                warn!("{} hook '{}' is not defined; skipping", label, name);
                return;
            }
        };
        let user_obj = SpicyObj::Symbol(user.to_owned());
        let handle_obj = SpicyObj::I64(handle);
        let args: Vec<&SpicyObj> = vec![&user_obj, &handle_obj];
        let mut stack = Stack::new(None, 0, handle, user);
        if let Err(e) = crate::eval::eval_call(self, &mut stack, &f, &args, &None, "") {
            warn!("{} hook '{}' failed (ignored): {}", label, name, e);
        }
    }

    /// Evaluate `query` through the pre-eval hook when one is set, then fire the
    /// post-eval hook. With no hooks, this is equivalent to `eval`.
    pub fn eval_with_pre_hook(
        &self,
        stack: &mut Stack,
        query: &SpicyObj,
        src: &str,
    ) -> SpicyResult<SpicyObj> {
        self.eval_with_pre_hook_if(stack, query, src, || true)
            .expect("unconditional evaluation")
    }

    /// Admit the hook and query body separately. The hook may block or close its
    /// own connection. Evaluate no user code while holding the handle map lock.
    pub(crate) fn eval_with_pre_hook_if(
        &self,
        stack: &mut Stack,
        query: &SpicyObj,
        src: &str,
        is_live: impl Fn() -> bool,
    ) -> Option<SpicyResult<SpicyObj>> {
        let hook = self.pre_eval_hook.read().clone();
        let rewritten = match hook {
            Some(name) if is_live() => self.rewrite_query(&name, stack, query, src).map(Some),
            Some(_) => return None,
            None => Ok(None),
        };
        if !is_live() {
            return None;
        }
        let result = match rewritten {
            Ok(rewritten) => self.eval(stack, rewritten.as_ref().unwrap_or(query), src),
            Err(err) => Err(err),
        };
        self.fire_post_eval_hook(stack, query, &result, src);
        Some(result)
    }

    fn rewrite_query(
        &self,
        name: &str,
        stack: &mut Stack,
        query: &SpicyObj,
        src: &str,
    ) -> SpicyResult<SpicyObj> {
        let f = self
            .get_var(name)
            .map_err(|_| SpicyError::EvalErr(format!("pre-eval hook '{}' is not defined", name)))?;
        if !matches!(f, SpicyObj::Fn(_)) {
            return Err(SpicyError::EvalErr(format!(
                "pre-eval hook '{}' is not a function",
                name
            )));
        }
        let user_obj = SpicyObj::Symbol(stack.user.clone());
        let handle_obj = SpicyObj::I64(stack.h);
        let args: Vec<&SpicyObj> = vec![&user_obj, &handle_obj, query];
        crate::eval::eval_call(self, stack, &f, &args, &None, src)
    }

    /// Atomically take the accumulated DataFrame for `id` and replace it with
    /// a 0-row frame of the same schema (`DataFrame::clear()`).
    ///
    /// Because both the read and reset happen under a single
    /// `self.vars.write()` guard, a concurrent `upsert_var` either lands
    /// fully before the drain (included in the returned frame) or fully
    /// after (accumulated into the next drain) — never split, never lost.
    ///
    /// Refuses to clear if column lengths disagree (torn frame from a failed
    /// mid-column extend); the buffer is left intact.
    pub fn drain(&self, id: &str) -> SpicyResult<SpicyObj> {
        let mut vars = self.vars.write();
        match vars.get_mut(id) {
            Some(obj) => match obj.mut_df() {
                Ok(df) => {
                    // Refuse to clear a torn frame (failed mid-column extend).
                    crate::utils::ensure_df_rectangular(df)?;
                    let empty = df.clear();
                    let taken = std::mem::replace(df, empty);
                    Ok(SpicyObj::DataFrame(taken))
                }
                Err(_) => Err(SpicyError::Err(
                    "drain only supports dataframe variables".to_owned(),
                )),
            },
            None => Err(SpicyError::NameErr(id.to_owned())),
        }
    }

    pub fn upsert_var(&self, id: &str, arg: &SpicyObj) -> SpicyResult<SpicyObj> {
        self.upsert_var_with_limit(id, arg, None)
    }

    /// Atomically append dataframe chunks without extending existing buffers.
    /// Snapshots retain the old rows; concurrent appends cannot overwrite each
    /// other. As with symbol upsert, incoming dtypes/timezones follow the table.
    /// Small chunks are compacted periodically by a separate worker by default.
    pub fn vstack_var(&self, id: &str, records: &DataFrame) -> SpicyResult<SpicyObj> {
        crate::utils::ensure_df_rectangular(records)?;
        let mut vars = self.vars.write();
        let Some(obj) = vars.get_mut_for_append(id) else {
            vars.insert(id.to_owned(), SpicyObj::DataFrame(records.clone()));
            if records.height() > 0 {
                vars.mark_appended(id);
                drop(vars);
                self.auto_compaction.ensure_started(&self.vars);
            }
            return Ok(SpicyObj::I64(records.height() as i64));
        };
        let df = obj.mut_df()?;
        crate::utils::ensure_df_rectangular(df)?;
        let records = crate::utils::coerce_extend_tz(df, records);
        let records = crate::utils::coerce_extend_dtypes(df, &records)?;
        let height_before = df.height();
        if let Err(e) = df.vstack_mut(&records) {
            // Like extend, vstack can fail after appending earlier columns.
            // Retain exactly the original rows when a later column fails.
            if df.columns().iter().any(|c| c.len() != height_before) {
                *df = df.head(Some(height_before));
            }
            return Err(SpicyError::Err(format!(
                "vstack failed (target left unchanged): {e}"
            )));
        }
        if records.height() > 0 {
            vars.mark_appended(id);
            drop(vars);
            self.auto_compaction.ensure_started(&self.vars);
        }
        Ok(SpicyObj::I64(records.height() as i64))
    }

    /// Configure automatic compaction of symbol-vstack buffers. Zero interval
    /// disables future passes; an in-flight pass may finish. Shutdown joins it.
    pub fn set_auto_compaction(&self, interval_ms: u64, target_rows: usize) -> SpicyResult<()> {
        self.auto_compaction.configure(&self.vars, interval_ms, target_rows)
    }

    /// Compact small chunks on the calling thread, outside the variable lock.
    /// A final atomic publish preserves concurrent vstack appends. Any other
    /// table mutation cancels publication instead of overwriting newer data.
    /// Returns the number of rows in the compacted snapshot, excluding appends.
    pub fn compact_var(&self, id: &str, target_rows: usize) -> SpicyResult<SpicyObj> {
        if target_rows == 0 {
            return Err(SpicyError::Err("compact target_rows must be positive".into()));
        }
        let (snapshot, token) = self.vars.write().begin_compaction(id)?;
        crate::variables::compact_and_publish(&self.vars, id, snapshot, token, target_rows)
            .map(|rows| SpicyObj::I64(rows as i64))
    }

    /// Append rows and retain the last `n` rows under the same write lock.
    /// Returns the number of incoming rows, including rows discarded by the limit.
    pub fn upsertn_var(&self, id: &str, arg: &SpicyObj, n: usize) -> SpicyResult<SpicyObj> {
        self.upsert_var_with_limit(id, arg, Some(n))
    }

    fn upsert_var_with_limit(
        &self,
        id: &str,
        arg: &SpicyObj,
        limit: Option<usize>,
    ) -> SpicyResult<SpicyObj> {
        let mut vars = self.vars.write();
        let obj = match vars.get_mut(id) {
            Some(obj) => obj,
            None => {
                if arg.is_df() {
                    let value = match limit {
                        Some(n) => SpicyObj::DataFrame(arg.df()?.tail(Some(n))),
                        None => arg.clone(),
                    };
                    vars.insert(id.to_owned(), value);
                    return Ok(SpicyObj::I64(arg.size() as i64));
                } else {
                    return Err(SpicyError::Err(format!(
                        "the first upsert is required to be a dataframe, got {}",
                        arg.get_type_name()
                    )));
                }
            }
        };
        let result = match obj.mut_df() {
            Ok(df) => match arg {
                SpicyObj::DataFrame(records) => {
                    let records = crate::utils::coerce_extend_tz(df, records);
                    let records = crate::utils::coerce_extend_dtypes(df, &records)?;
                    if let Some(n) = limit {
                        crate::utils::extend_df_bounded_atomic(df, &records, n)?;
                    } else {
                        crate::utils::extend_df_atomic(df, &records)?;
                    }
                    Ok(SpicyObj::I64(records.height() as i64))
                }
                SpicyObj::MixedList(list) => {
                    let df1 = convert_list_to_df(list, df)?;
                    let df1 = crate::utils::coerce_extend_tz(df, &df1);
                    if let Some(n) = limit {
                        crate::utils::extend_df_bounded_atomic(df, &df1, n)?;
                    } else {
                        crate::utils::extend_df_atomic(df, &df1)?;
                    }
                    Ok(SpicyObj::I64(df1.height() as i64))
                }
                _ => Err(SpicyError::Err(format!(
                    "only allows to upsert (dataframe|list) to dataframe id, got {}",
                    arg.get_type_name()
                ))),
            },
            Err(_) => Err(SpicyError::Err(
                "only allows to upsert data to dataframe id".to_owned(),
            )),
        }?;
        Ok(result)
    }

    pub fn insert_var(&self, id: &str, args: &SpicyObj, by: &[&str]) -> SpicyResult<SpicyObj> {
        let mut vars = self.vars.write();
        let count: usize;
        let df = {
            let arg0 = match vars.get_mut(id) {
                Some(obj) => obj,
                None => {
                    if args.is_df() {
                        let df = args.df().unwrap().clone();
                        let df = df
                            .lazy()
                            .group_by(by)
                            .agg([col("*").last()])
                            .collect()
                            .map_err(|e| SpicyError::Err(e.to_string()))?;
                        count = df.height();
                        vars.insert(id.to_owned(), SpicyObj::DataFrame(df));
                        return Ok(SpicyObj::I64(count as i64));
                    } else {
                        return Err(SpicyError::Err(format!(
                            "the first insert is required to be a dataframe, got {}",
                            args.get_type_name()
                        )));
                    }
                }
            };
            match arg0.mut_df() {
                Ok(df) => {
                    count = df.height();
                    match args {
                        SpicyObj::DataFrame(records) => {
                            let records = crate::utils::coerce_extend_tz(df, records);
                            let records = crate::utils::coerce_extend_dtypes(df, &records)?;
                            crate::utils::extend_df_atomic(df, &records)?;
                            df.clone()
                        }
                        SpicyObj::MixedList(list) => {
                            let records = convert_list_to_df(list, df)?;
                            let records = crate::utils::coerce_extend_tz(df, &records);
                            crate::utils::extend_df_atomic(df, &records)?;
                            df.clone()
                        }
                        _ => {
                            return Err(SpicyError::Err(format!(
                                "only allows to insert (dataframe|list) to dataframe id, got {}",
                                args.get_type_name()
                            )));
                        }
                    }
                }
                Err(_) => {
                    return Err(SpicyError::Err(
                        "only allows to insert data to dataframe id".to_owned(),
                    ));
                }
            }
        };
        let df = df
            .lazy()
            .group_by(by)
            .agg([col("*").last()])
            .collect()
            .map_err(|e| SpicyError::Err(e.to_string()))?;
        let updated_count = df.height();
        vars.insert(id.to_owned(), SpicyObj::DataFrame(df));
        Ok(SpicyObj::I64(updated_count as i64 - count as i64))
    }

    pub fn list_vars(&self, pattern: &str) -> SpicyResult<DataFrame> {
        let vars: DataFrame = {
            let mut vars: Vec<String> = vec![];
            let mut displays: Vec<String> = vec![];
            let mut types: Vec<String> = vec![];
            let mut columns: Vec<String> = vec![];
            let mut is_built_in: Vec<bool> = vec![];
            let var_map = self.vars.read();
            for (k, v) in var_map.iter() {
                if pattern.is_empty() || k.starts_with(pattern) {
                    vars.push(k.to_owned());
                    displays.push(v.to_string());
                    types.push(v.get_type_name());
                    if let SpicyObj::DataFrame(df) = v {
                        columns.push(
                            df.get_column_names()
                                .iter()
                                .map(|c| c.as_str())
                                .collect::<Vec<&str>>()
                                .join("|"),
                        );
                    } else {
                        columns.push("".to_string());
                    }
                    match v.fn_() {
                        Ok(func) => is_built_in.push(func.is_built_in_fn()),
                        Err(_) => is_built_in.push(false),
                    }
                }
            }
            DataFrame::new(
                vars.len(),
                vec![
                    Column::new("name".into(), vars),
                    Column::new("display".into(), displays),
                    Column::new("type".into(), types),
                    Column::new("columns".into(), columns),
                    Column::new("is_built_in".into(), is_built_in),
                ],
            )
            .map_err(|e| SpicyError::EvalErr(e.to_string()))?
        };
        let par_df_vars = {
            let mut vars: Vec<String> = vec![];
            let mut displays: Vec<String> = vec![];
            let mut types: Vec<String> = vec![];
            let mut columns: Vec<String> = vec![];
            let mut is_built_in: Vec<bool> = vec![];
            let par_df_map = self.par_df.read();
            for (k, v) in par_df_map.iter() {
                if pattern.is_empty() || k.starts_with(pattern) {
                    vars.push(k.to_owned());
                    displays.push(v.to_string());
                    types.push("par_df".to_string());
                    let cols = {
                        let mut tmp_lf = v.scan_partition(0)?;
                        match tmp_lf.collect_schema() {
                            Ok(schema) => schema
                                .iter_names()
                                .map(|n| n.as_str())
                                .collect::<Vec<&str>>()
                                .join("|"),
                            Err(_) => "".to_string(),
                        }
                    };
                    columns.push(cols);
                    is_built_in.push(false);
                }
            }
            DataFrame::new(
                vars.len(),
                vec![
                    Column::new("name".into(), vars),
                    Column::new("display".into(), displays),
                    Column::new("type".into(), types),
                    Column::new("columns".into(), columns),
                    Column::new("is_built_in".into(), is_built_in),
                ],
            )
            .map_err(|e| SpicyError::EvalErr(e.to_string()))?
        };
        vars.vstack(&par_df_vars)
            .map_err(|e| SpicyError::EvalErr(e.to_string()))
    }

    pub fn replay_q_msgs_log(
        &self,
        file: &str,
        start: i64,
        end: i64,
        table_names: &Vec<&str>,
        handle: i64,
    ) -> SpicyResult<SpicyObj> {
        if end == 0 {
            info!("no messages to replay");
            return Ok(SpicyObj::I64(0));
        }
        let mut skip = 8;
        let size_file = file.replace(".data", ".size");
        let size_bytes = fs::read(size_file).map_err(|e| SpicyError::EvalErr(e.to_string()))?;
        let length = size_bytes.len() / 4;
        let ptr = size_bytes.as_ptr() as *const u32;
        let msgs_size = unsafe { core::slice::from_raw_parts(ptr, length) };
        let is_sub_all = table_names.is_empty();

        info!("total messages length on disk: {}", msgs_size.len());

        if start > msgs_size.len() as i64 {
            info!("already loaded all messages, no messages to replay");
            return Ok(SpicyObj::I64(0));
        }

        info!("replaying messages log from {} to {}", start + 1, end);

        let end = if end > msgs_size.len() as i64 {
            msgs_size.len() as i64
        } else {
            end
        };

        if start > 0 {
            for i in msgs_size.iter().take(start as usize) {
                skip += *i as usize;
            }
        }

        let handle_idx = handle as usize;
        if handle_idx >= MAX_HANDLE_NUM {
            return Err(SpicyError::HandleOutOfRangeErr(handle, MAX_HANDLE_NUM));
        }
        let tick_count = { self.tick_count.read()[handle_idx] as usize };

        let mut msgs_file = fs::OpenOptions::new()
            .read(true)
            .open(file)
            .map_err(|e| SpicyError::EvalErr(e.to_string()))?;
        msgs_file
            .seek(SeekFrom::Start(skip as u64))
            .map_err(|e| SpicyError::EvalErr(e.to_string()))?;

        let pb = ProgressBar::new((end - start) as u64);
        let style = ProgressStyle::with_template(
            "[{elapsed_precise}] {spinner:.green} [{bar:100.cyan/blue}] {pos:>7}/{len:>7}",
        )
        .unwrap();

        pb.set_style(style);

        let mut count = start as usize;
        let mut pb_counter: u64 = 0;
        for i in msgs_size.iter().take(end as usize).skip(start as usize) {
            let size = *i;
            // The size comes from the sidecar file: never allocate on its word.
            let msg = utils::read_len_from(&mut msgs_file, size as u64)
                .map_err(|e| SpicyError::EvalErr(e.to_string()))?;
            let table_name = read_q_table_name(&msg)?;

            if is_sub_all || table_names.contains(&table_name.as_str()) {
                if count >= tick_count {
                    let list = serde6::deserialize(&msg, &mut 0, false)?;
                    let res = self.eval(&mut Stack::with_handle(handle), &list, "");
                    if res.is_err() {
                        let err = res.err().unwrap();
                        error!("failed to replay {} message, error: {}", i, err);
                        pb.finish_and_clear();
                        return Err(err); // TODO: remove this
                    }
                }
                count += 1;
            }
            pb_counter += 1;
            if pb_counter.is_multiple_of(100) {
                pb.inc(100);
            }
        }
        let replayed_count = count - tick_count;
        pb.finish();
        info!("replayed {} messages after filtering", replayed_count);
        Ok(SpicyObj::I64(replayed_count as i64))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn replay_chili_msgs_log(
        &self,
        path: &str,
        start: i64,
        end: i64,
        start_time: i64,
        table_names: &Vec<&str>,
        eval: bool,
        handle: i64,
    ) -> SpicyResult<SpicyObj> {
        let mut file = OpenOptions::new()
            .read(true)
            .open(path)
            .map_err(|e| SpicyError::Err(e.to_string()))?;
        if file
            .metadata()
            .map_err(|e| SpicyError::Err(e.to_string()))?
            .len()
            == 0
        {
            return Ok(SpicyObj::I64(0));
        }

        // Gzip whole-file archives (`.seq.gz` or gzip magic `1f 8b`).
        let mut magic = [0u8; 2];
        file.read_exact(&mut magic)
            .map_err(|e| SpicyError::Err(e.to_string()))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|e| SpicyError::Err(e.to_string()))?;
        let mut reader: Box<dyn Read> = if magic == [0x1f, 0x8b] {
            Box::new(flate2::read::GzDecoder::new(file))
        } else {
            Box::new(file)
        };

        let mut file_header = [0u8; 8];
        reader
            .read_exact(&mut file_header)
            .map_err(|e| SpicyError::Err(e.to_string()))?;
        if file_header != [255, 0, 0, 0, 0, 0, 0, 0] {
            return Err(SpicyError::Err("not a sequence file".to_string()));
        }

        let mut header = [0u8; 16];
        let mut read_msg_count = 0;
        let mut i = 0;
        let mut any = vec![];

        let pb = ProgressBar::new(end as u64);
        let style = ProgressStyle::with_template(
            "[{elapsed_precise}] {spinner:.green} [{bar:100.cyan/blue}] {pos:>7}/{len:>7}",
        )
        .unwrap();
        pb.set_style(style);

        while i < end {
            let res = reader.read_exact(&mut header);
            if res.is_err() {
                break;
            }
            let size = u64::from_le_bytes(header[..8].try_into().unwrap());
            if size == 0 {
                break;
            }
            let utc_time = u64::from_le_bytes(header[8..16].try_into().unwrap()) as i64;
            if (start_time > 0 && utc_time < start_time) || i < start {
                // Read-and-discard so gzip streams (non-seekable) can skip.
                let mut discard = reader.by_ref().take(size);
                match std::io::copy(&mut discard, &mut std::io::sink()) {
                    Ok(n) if n == size => {}
                    Ok(_) => {
                        warn!(
                            "torn skip at index {} — stopping replay at last good frame",
                            i
                        );
                        break;
                    }
                    Err(e) => {
                        warn!(
                            "torn skip at index {}: {} — stopping replay at last good frame",
                            i, e
                        );
                        break;
                    }
                }
                i += 1;
                pb.inc(1);
                continue;
            }
            read_msg_count += 1;
            // The size comes from the log: a corrupt length is a torn frame,
            // never an allocation.
            let buffer = match utils::read_len_from(&mut reader, size as u64) {
                Ok(b) => b,
                Err(e) => {
                    warn!(
                        "torn frame at index {}: {} — stopping replay at last good frame",
                        i, e
                    );
                    break;
                }
            };
            let list = match std::panic::catch_unwind(|| serde9::deserialize(&buffer, &mut 0)) {
                Ok(Ok(l)) => l,
                Ok(Err(e)) => {
                    let err = e.to_string();
                    warn!(
                        "corrupt frame at index {}: {} — skipping and continuing",
                        i, err
                    );
                    self.fire_on_bad_msg_hook(i, &err, Some(&buffer));
                    i += 1;
                    pb.inc(1);
                    continue;
                }
                Err(_) => {
                    let err = "deserialize panic".to_string();
                    warn!(
                        "corrupt frame at index {} caused panic — skipping and continuing",
                        i
                    );
                    self.fire_on_bad_msg_hook(i, &err, Some(&buffer));
                    i += 1;
                    pb.inc(1);
                    continue;
                }
            };
            if eval {
                if table_names.is_empty()
                    || table_names.contains(
                        &list
                            .as_vec()?
                            .get(1)
                            .unwrap_or(&SpicyObj::String("".to_string()))
                            .str()?,
                    )
                {
                    let res = self.eval(&mut Stack::with_handle(handle), &list, "");
                    if let Err(err) = res {
                        let msg = err.to_string();
                        error!(
                            "failed to replay {} message, error: {}",
                            read_msg_count, msg
                        );
                        // Continue when a bad-msg hook is registered (TorQ-style);
                        // otherwise preserve prior halt-on-apply-error behaviour.
                        if self.fire_on_bad_msg_hook(i, &msg, Some(&buffer)) {
                            i += 1;
                            pb.inc(1);
                            continue;
                        }
                        return Err(err);
                    }
                }
            } else {
                any.push(list);
            }
            i += 1;
            pb.inc(1);
        }
        pb.set_length(i as u64);
        pb.finish();
        if eval {
            Ok(SpicyObj::I64(read_msg_count))
        } else {
            Ok(SpicyObj::MixedList(any))
        }
    }

    /// Seed the application counter from the count observed by the locked writer.
    pub(crate) fn open_tick_log(&self, path: &str) -> SpicyResult<SpicyObj> {
        let _gate = self.lpt_lock.lock();
        let (writer, kind, count) = utils::prepare_writer(path, true)?;
        let uri = format!("file://{path}");
        let handle = self.register_handle(
            Some(writer),
            &uri,
            &uri,
            false,
            IpcType::Chili,
            kind,
            0,
            count,
            None,
            None,
        )?;
        self.set_tick_count(0, count)?;
        Ok(SpicyObj::I64(handle.number))
    }

    pub fn open_handle(&self, uri: &str, h: i64) -> SpicyResult<SpicyObj> {
        let (uri, reconnect) = if h > 0 {
            let handles = self.handle.read();
            let handle = handles.get(&h).ok_or(SpicyError::InvalidHandleErr(h))?;
            (handle.uri.clone(), Some(handle.conn_id))
        } else {
            (uri.to_owned(), None)
        };

        let err = SpicyError::EvalErr(format!(
            "invalid uri format, expected\n\
            - 'q://host:port[:user:password]'\n\
            - 'chili://host:port[:user:password]'\n\
            - 'file://path'\n\
            got '{}'",
            uri
        ));

        let (ipc_type, socket, version) = match uri.split_once("://") {
            Some((schema, path)) => {
                if schema == "q" {
                    (IpcType::Q, path, 6)
                } else if schema == "chili" {
                    (IpcType::Chili, path, 9)
                } else if schema == "file" {
                    // Two writers on one log keep independent offsets and the
                    // second open truncates at the last complete frame: refuse.
                    if let Some((open_h, _)) = self
                        .handle
                        .read()
                        .iter()
                        .find(|(_, hd)| hd.uri == uri && hd.conn_type != ConnType::Disconnected)
                    {
                        return Err(SpicyError::Err(format!(
                            "'{}' is already open as handle {}",
                            uri, open_h
                        )));
                    }
                    let (rw, conn_type, msg_count) = utils::prepare_file_writer(path)?;
                    let handle = self.register_handle(
                        Some(rw),
                        &format!("file://{}", path),
                        &uri,
                        false,
                        IpcType::Chili,
                        conn_type,
                        0,
                        msg_count,
                        None,
                        None,
                    )?;
                    return Ok(SpicyObj::I64(handle.number));
                } else {
                    return Err(err);
                }
            }
            None => return Err(err),
        };

        let (host, port, user, password) = unpack_socket(socket)?;

        let handshake_timeout = Duration::from_secs(AUTH_TIMEOUT_SECS);
        let mut stream = connect_with_timeout(&host, &port, handshake_timeout)?;
        // Non-fatal: the connection still works, just with Nagle delays.
        let _ = stream.set_nodelay(true);

        // A listener that cannot accept (e.g. out of file descriptors) leaves a
        // queued connect waiting forever for the version byte.
        let _ = stream.set_read_timeout(Some(handshake_timeout));
        let _ = stream.set_write_timeout(Some(handshake_timeout));
        let remote_version = send_auth(&mut stream, &user, &password, version)?;
        let _ = stream.set_read_timeout(None);
        let _ = stream.set_write_timeout(None);

        if remote_version != version {
            // The peer may already have reset the socket (ENOTCONN).
            let _ = stream.shutdown(std::net::Shutdown::Both);
            return Err(SpicyError::Err(format!(
                "mismatched version, remote: {}, local: {}, use `q:// for q process",
                remote_version, version
            )));
        }

        let is_local = host.starts_with("localhost") || host.starts_with("127.0.0.1");
        // Keep a dup so disconnect/shutdown can `shutdown(Both)` the socket even
        // after the stream has moved into a subscriber reader thread; otherwise
        // that thread (and the peer's side) stays alive forever.
        let shutdown_dup = stream.try_clone().ok();
        let handle = self.register_handle(
            Some(Box::new(stream)),
            &format!("{}://{}:{}", ipc_type, host, port),
            &uri,
            is_local,
            ipc_type,
            ConnType::Outgoing,
            h,
            0,
            shutdown_dup,
            reconnect,
        )?;
        Ok(SpicyObj::I64(handle.number))
    }

    pub fn close_handle(&self, handle_num: &i64) -> SpicyResult<SpicyObj> {
        let (conn_id, rw_arc) = {
            let handles = self.handle.read();
            let Some(handle) = handles.get(handle_num) else {
                return Ok(SpicyObj::Null);
            };
            (handle.conn_id, handle.rw.clone())
        };
        if let Some(rw) = rw_arc {
            if let Err(e) = rw.lock().stream.flush() {
                warn!("close_handle flush failed on handle {}: {}", handle_num, e);
            }
        }
        let mut removed = {
            let mut handle = self.handle.write();
            if handle.get(handle_num).map(|hd| hd.conn_id) != Some(conn_id) {
                return Ok(SpicyObj::Null);
            }
            handle.shift_remove(handle_num).unwrap()
        };
        Self::shutdown_handle_io(&mut removed);
        // Keep the slot reserved through the purge, after socket shutdown has
        // unblocked any publisher holding the topic map across a write.
        self.purge_subscriber(*handle_num);
        drop(removed);
        Ok(SpicyObj::Null)
    }

    /// `conn_id` of the connection currently registered under `h`.
    pub fn conn_id(&self, h: i64) -> Option<u64> {
        self.handle.read().get(&h).map(|hd| hd.conn_id)
    }

    /// Whether connection `conn_id` is still registered under `h` and not
    /// closed or shed. Readers check this before evaluating each frame.
    pub(crate) fn is_conn_live(&self, h: i64, conn_id: u64) -> bool {
        self.handle
            .read()
            .get(&h)
            .is_some_and(|hd| hd.conn_id == conn_id && hd.conn_type != ConnType::Disconnected)
    }

    pub(crate) fn registered_handle(&self, h: i64) -> Option<RegisteredHandle> {
        self.handle.read().get(&h).map(|handle| RegisteredHandle {
            number: h,
            conn_id: handle.conn_id,
            _slot: Arc::clone(&handle.slot),
        })
    }

    pub(crate) fn reserve_eval_slot(&self, h: i64) -> Option<Arc<()>> {
        self.handle_slots.lock().get(h as usize)?.upgrade()
    }

    /// Remove every subscription and handshake buffer of `h`. Handle numbers
    /// are reused, so a dead subscriber must not stay in the topic map. Takes
    /// `topic_map`; never call it while holding the handle map.
    pub fn purge_subscriber(&self, h: i64) {
        self.purge_subscriber_for(h, None);
    }

    fn purge_subscriber_for(&self, h: i64, conn_id: Option<u64>) {
        let mut topic_map = self.topic_map.write();
        let handles = self.handle.read();
        if let Some(conn_id) = conn_id
            && handles.get(&h).is_some_and(|hd| hd.conn_id != conn_id)
        {
            return;
        }
        for subs in topic_map.values_mut() {
            subs.retain(|s| s.handle != h);
        }
        self.pending_frames.lock().remove(&h);
    }

    pub fn rotate_handle(&self, handle_num: &i64, uri: &str) -> SpicyResult<SpicyObj> {
        self.rotate_handle_ex(handle_num, uri, None)
    }

    /// Rotate a log handle to `uri`. With `also_tick`, that counter slot is set
    /// to the new file's message count in the same `lpt_lock` section, so no
    /// `lpt` can land between the rotation and the counter reset (a tickerplant
    /// keeps its replay bound in `tick[0]`). Rotating to the file that is
    /// already open changes nothing, counters included.
    pub fn rotate_handle_ex(
        &self,
        handle_num: &i64,
        uri: &str,
        also_tick: Option<usize>,
    ) -> SpicyResult<SpicyObj> {
        if let Some(i) = also_tick
            && i >= MAX_HANDLE_NUM
        {
            return Err(SpicyError::HandleOutOfRangeErr(i as i64, MAX_HANDLE_NUM));
        }
        // If the uri already exists in handles, do nothing
        {
            let handles = self.handle.read();
            if handles.values().any(|h| h.uri == uri) {
                return Ok(SpicyObj::Null);
            }
        }
        match uri.split_once("://") {
            Some(("file", path)) => {
                // Mutually exclusive with `lpt` so a mid-rotation sync cannot stamp
                // Sequence onto the fresh New entry (or write a frame into the new
                // file without the magic header). Lock order matches `lpt`:
                // lpt_lock → handle → rw → tick_count.
                let _gate = self.lpt_lock.lock();
                let (rw, conn_type, msg_count) = utils::prepare_writer(path, also_tick.is_some())?;
                let idx = *handle_num as usize;
                if *handle_num < 0 || idx >= MAX_HANDLE_NUM {
                    return Err(SpicyError::HandleOutOfRangeErr(*handle_num, MAX_HANDLE_NUM));
                }
                // Flush (fdatasync) the old handle before replacing it
                {
                    let rw_arc = {
                        let handles = self.handle.read();
                        handles
                            .get(handle_num)
                            .and_then(|h| h.rw.as_ref().map(Arc::clone))
                    };
                    if let Some(rw) = rw_arc {
                        rw.lock()
                            .stream
                            .flush()
                            .map_err(|e| SpicyError::Err(e.to_string()))?;
                    }
                }
                let _registration = self.register_handle(
                    Some(rw),
                    &format!("file://{}", path),
                    uri,
                    false,
                    IpcType::Chili,
                    conn_type,
                    *handle_num,
                    msg_count,
                    None,
                    None,
                )?;
                // After `set_handle`: the documented order is handle → tick_count.
                let count = if conn_type == ConnType::New {
                    0
                } else {
                    msg_count
                };
                let mut tick_count = self.tick_count.write();
                tick_count[idx] = count;
                if let Some(i) = also_tick {
                    tick_count[i] = count;
                }
                Ok(SpicyObj::Null)
            }
            _ => Err(SpicyError::EvalErr(format!(
                "invalid file uri format, expected 'file://path', got '{}'",
                uri
            ))),
        }
    }

    pub fn exists_handle(&self, handle_num: &i64) -> SpicyResult<SpicyObj> {
        Ok(SpicyObj::Boolean(
            self.handle.read().contains_key(handle_num),
        ))
    }

    pub fn fsync_handle(&self, handle_num: &i64) -> SpicyResult<SpicyObj> {
        let rw_arc = {
            let handles = self.handle.read();
            let h = handles
                .get(handle_num)
                .ok_or(SpicyError::InvalidHandleErr(*handle_num))?;
            h.rw.as_ref().map(Arc::clone)
        };
        if let Some(rw) = rw_arc {
            rw.lock()
                .stream
                .flush()
                .map_err(|e| SpicyError::Err(e.to_string()))?;
        }
        Ok(SpicyObj::Null)
    }

    pub fn list_handle(&self) -> SpicyResult<DataFrame> {
        let handles = self.handle.read();
        let len = handles.len();
        let mut num = Vec::with_capacity(len);
        let mut socket = Vec::with_capacity(len);
        let mut conn_type = Vec::with_capacity(len);
        let mut ipc_type = Vec::with_capacity(len);
        let mut is_local = Vec::with_capacity(len);
        let mut on_disconnected = Vec::with_capacity(len);
        for (k, v) in handles.iter() {
            num.push(*k);
            socket.push(v.socket.clone());
            conn_type.push(format!("{:?}", v.conn_type));
            ipc_type.push(format!("{:?}", v.ipc_type));
            is_local.push(v.is_local);
            on_disconnected.push(v.on_disconnected.clone().unwrap_or_default());
        }
        DataFrame::new(
            len,
            vec![
                Column::new("num".into(), num),
                Column::new("socket".into(), socket),
                Column::new("conn_type".into(), conn_type),
                Column::new("ipc_type".into(), ipc_type),
                Column::new("is_local".into(), is_local),
                Column::new("on_disconnected".into(), on_disconnected),
            ],
        )
        .map_err(|e| SpicyError::EvalErr(e.to_string()))
    }

    pub fn disconnect_handle(&self, handle_num: &i64) -> SpicyResult<SpicyObj> {
        let conn_id = self
            .conn_id(*handle_num)
            .ok_or(SpicyError::InvalidHandleErr(*handle_num))?;
        self.disconnect_handle_for(*handle_num, conn_id)?;
        Ok(SpicyObj::Null)
    }

    pub(crate) fn disconnect_handle_for(
        &self,
        h: i64,
        conn_id: u64,
    ) -> SpicyResult<Option<String>> {
        let (callback, _slot) = {
            let mut handle = self.handle.write();
            let hd = handle
                .get_mut(&h)
                .filter(|hd| hd.conn_id == conn_id)
                .ok_or(SpicyError::InvalidHandleErr(h))?;
            Self::shutdown_handle_io(hd);
            (hd.on_disconnected.clone(), Arc::clone(&hd.slot))
        };
        self.purge_subscriber_for(h, Some(conn_id));
        Ok(callback)
    }

    /// Shut down a handle's socket and mark it disconnected. Idempotent.
    ///
    /// Drops the writer Arc and the shutdown-clone so the kernel FDs close once
    /// no other holders remain (e.g. an in-flight `sync`). Leaving them in the
    /// map stranded two CLOSED descriptors per departed peer.
    fn shutdown_handle_io(h: &mut Handle) {
        h.conn_type = ConnType::Disconnected;
        if let Some(s) = h.shutdown_handle.take() {
            let _ = s.shutdown(std::net::Shutdown::Both);
            drop(s);
        }
        // Drop the accept-path writer Arc so its FD is released with the map entry.
        h.rw = None;
        // Drop the queue sender too: the writer thread parked in `recv()` exits
        // and releases the socket it owns.
        if let Some(q) = h.queued.take() {
            q.disconnected
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    /// Outbound queue mode / frame bound for Publishing subscribers:
    /// `< 0` direct blocking write, `0` queued unbounded (default), `> 0` shed above n frames.
    /// Applies to handles promoted after the call.
    pub fn set_subscriber_queue_max(&self, n: i64) {
        self.subscriber_queue_max
            .store(n, std::sync::atomic::Ordering::Relaxed);
    }

    /// Byte bound on a Publishing subscriber's queue (`0` = none).
    pub fn set_subscriber_queue_max_bytes(&self, n: i64) {
        self.subscriber_queue_max_bytes
            .store(n.max(0), std::sync::atomic::Ordering::Relaxed);
    }

    /// Grace window: how long a queue must stay over a bound before the
    /// subscriber is shed (`0` = at the first breach).
    pub fn set_subscriber_queue_grace_ms(&self, ms: i64) {
        self.subscriber_queue_grace_ms
            .store(ms.max(0), std::sync::atomic::Ordering::Relaxed);
    }

    pub fn subscriber_queue_max(&self) -> i64 {
        self.subscriber_queue_max
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn subscriber_queue_max_bytes(&self) -> i64 {
        self.subscriber_queue_max_bytes
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn subscriber_queue_grace_ms(&self) -> i64 {
        self.subscriber_queue_grace_ms
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Set inbound IPC eval wall-clock timeout in milliseconds (`0` = off).
    pub fn set_eval_timeout_ms(&self, ms: i64) {
        self.eval_timeout_ms
            .store(ms.max(0), std::sync::atomic::Ordering::Relaxed);
    }

    pub fn eval_timeout_ms(&self) -> i64 {
        self.eval_timeout_ms
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn set_shutdown_handle(&self, h: &i64, s: std::net::TcpStream) {
        if let Some(hd) = self.handle.write().get_mut(h) {
            hd.shutdown_handle = Some(s);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_handle(
        &self,
        rw: Option<Box<dyn ReadWrite>>,
        socket: &str,
        uri: &str,
        is_local: bool,
        ipc_type: IpcType,
        conn_type: ConnType,
        h: i64,
    ) -> SpicyResult<SpicyObj> {
        self.register_handle(
            rw, socket, uri, is_local, ipc_type, conn_type, h, 0, None, None,
        )
        .map(|handle| SpicyObj::I64(handle.number))
    }

    #[allow(clippy::too_many_arguments)]
    fn register_handle(
        &self,
        rw: Option<Box<dyn ReadWrite>>,
        socket: &str,
        uri: &str,
        is_local: bool,
        ipc_type: IpcType,
        conn_type: ConnType,
        h: i64,
        message_count: i64,
        shutdown_handle: Option<TcpStream>,
        reconnect: Option<u64>,
    ) -> SpicyResult<RegisteredHandle> {
        let mut handle = self.handle.write();
        let existing = handle.get(&h);
        if let Some(conn_id) = reconnect
            && existing.map(|hd| hd.conn_id) != Some(conn_id)
        {
            return Err(SpicyError::InvalidHandleErr(h));
        }
        let on_disconnected = if reconnect.is_some() {
            existing.and_then(|hd| hd.on_disconnected.clone())
        } else {
            None
        };
        let (h, slot) = if let Some(existing) = existing {
            (h, Arc::clone(&existing.slot))
        } else {
            let mut slots = self.handle_slots.lock();
            let index = (FIRST_HANDLE_NUM..MAX_HANDLE_NUM)
                .find(|&index| match handle.get(&(index as i64)) {
                    Some(hd) => {
                        hd.inbound
                            && hd.conn_type == ConnType::Disconnected
                            && Arc::strong_count(&hd.slot) == 1
                    }
                    None => slots[index].strong_count() == 0,
                })
                .ok_or_else(|| SpicyError::Err("no free handle slots".into()))?;
            let slot = Arc::new(());
            slots[index] = Arc::downgrade(&slot);
            self.tick_count.write()[index] = message_count;
            (index as i64, slot)
        };
        let conn_id = self
            .next_conn_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let previous = handle.insert(
            h,
            Handle {
                rw: rw.map(|b| {
                    Arc::new(Mutex::new(HandleWriter {
                        message_count,
                        stream: b,
                        conn_type,
                    }))
                }),
                socket: socket.to_owned(),
                uri: uri.to_owned(),
                is_local,
                ipc_type,
                conn_type,
                on_disconnected,
                shutdown_handle,
                queued: None,
                hold: None,
                conn_id,
                slot: Arc::clone(&slot),
                inbound: conn_type == ConnType::Incoming,
            },
        );
        if let Some(mut previous) = previous {
            Self::shutdown_handle_io(&mut previous);
        }
        Ok(RegisteredHandle {
            number: h,
            conn_id,
            _slot: slot,
        })
    }

    pub fn set_callback(&self, h: &i64, callback: String) -> SpicyResult<()> {
        let mut handle = self.handle.write();
        if let Some(handle) = handle.get_mut(h) {
            handle.on_disconnected = Some(callback);
        } else {
            return Err(SpicyError::InvalidHandleErr(*h));
        }
        Ok(())
    }

    pub fn get_callback(&self, h: &i64) -> SpicyResult<String> {
        let handle = self.handle.read();
        if let Some(handle) = handle.get(h) {
            Ok(handle.on_disconnected.clone().unwrap_or_default())
        } else {
            Err(SpicyError::InvalidHandleErr(*h))
        }
    }

    /// Start reading a Subscribing (outgoing) handle: frames are evaluated as
    /// they arrive. See [`handle_publisher_ex`] to start in hold mode.
    pub fn handle_publisher(&self, h: &i64) -> SpicyResult<()> {
        self.handle_publisher_ex(h, false)
    }

    /// Start the reader thread for an outgoing handle. With `hold`, Async
    /// frames are parked in [`Handle::hold`] until [`release_held`] applies
    /// them and switches the handle live (`.handle.holding` / `.handle.release`).
    pub fn handle_publisher_ex(&self, h: &i64, hold: bool) -> SpicyResult<()> {
        let hold_arc = hold.then(|| {
            Arc::new(Mutex::new(HoldState {
                holding: true,
                frames: Vec::new(),
            }))
        });
        let arc_self =
            self.arc_self.read().upgrade().ok_or_else(|| {
                SpicyError::Err("engine has no shared reference (arc_self)".into())
            })?;
        let mut handles = self.handle.write();
        // Validate before removing: every error below must leave the handle
        // (a tick log, an inbound client, a live subscription) in the map.
        match handles.get(h) {
            None => {}
            Some(handle) => {
                if handle.conn_type != ConnType::Outgoing {
                    return Err(SpicyError::Err(format!(
                        "requires an outgoing connection for subscribing, got {:?}",
                        handle.conn_type
                    )));
                }
                match handle.rw.as_ref() {
                    None => {
                        return Err(SpicyError::Err(format!(
                            "handle {} has no socket to read from",
                            h
                        )));
                    }
                    Some(rw) if Arc::strong_count(rw) > 1 => {
                        return Err(SpicyError::Err(
                            "handle rw still shared; cannot start reader".into(),
                        ));
                    }
                    Some(_) => {}
                }
                if handle.ipc_type != IpcType::Q && handle.ipc_type != IpcType::Chili {
                    return Err(SpicyError::EvalErr(format!(
                        "invalid ipc type: {:?}, requires q or chili",
                        handle.ipc_type
                    )));
                }
            }
        }
        let publisher = handles.shift_remove(h);

        match publisher {
            Some(handle) => {
                let h = *h;
                let registration = RegisteredHandle {
                    number: h,
                    conn_id: handle.conn_id,
                    _slot: Arc::clone(&handle.slot),
                };
                let is_local = handle.is_local;
                let ipc_type = handle.ipc_type;
                let mut rw_box = Arc::try_unwrap(handle.rw.unwrap())
                    .map_err(|_| {
                        SpicyError::Err("handle rw still shared; cannot start reader".into())
                    })?
                    .into_inner()
                    .stream;
                handles.insert(
                    h,
                    Handle {
                        rw: None,
                        socket: handle.socket,
                        uri: handle.uri,
                        is_local,
                        ipc_type,
                        conn_type: ConnType::Subscribing,
                        on_disconnected: handle.on_disconnected,
                        // Carried over so shutdown can unblock the reader thread.
                        shutdown_handle: handle.shutdown_handle,
                        // Subscribing (OUTGOING) handle — never queue-shed.
                        queued: None,
                        hold: hold_arc.clone(),
                        conn_id: handle.conn_id,
                        slot: handle.slot,
                        inbound: handle.inbound,
                    },
                );
                let user = self.user.clone();
                if ipc_type == IpcType::Q {
                    thread::spawn(move || {
                        utils::handle_registered_q_conn(
                            &mut rw_box,
                            is_local,
                            registration,
                            arc_self,
                            &user,
                            hold_arc,
                        );
                    });
                } else if ipc_type == IpcType::Chili {
                    thread::spawn(move || {
                        utils::handle_registered_chili_conn(
                            &mut rw_box,
                            is_local,
                            registration,
                            arc_self,
                            &user,
                            hold_arc,
                        );
                    });
                } else {
                    return Err(SpicyError::EvalErr(format!(
                        "invalid ipc type: {:?}, requires q or chili",
                        ipc_type
                    )));
                }
                Ok(())
            }
            None => Err(SpicyError::InvalidHandleErr(*h)),
        }
    }

    /// Mirror `conn_type` onto the handle map after I/O.
    ///
    /// Only updates when `rw_arc` is still the map entry's writer — a `sync`
    /// that started on a pre-rotation Arc must not stamp Sequence onto a fresh
    /// New entry. Call only after dropping the per-handle `rw` mutex (never
    /// hold `rw` and `handle.write()` together).
    fn set_conn_type_if_writer(
        &self,
        h: &i64,
        rw_arc: &Arc<Mutex<HandleWriter>>,
        conn_type: ConnType,
    ) {
        if let Some(hd) = self.handle.write().get_mut(h) {
            if hd
                .rw
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, rw_arc))
            {
                hd.conn_type = conn_type;
            }
        }
    }

    pub fn sync(&self, h: &i64, msg: &SpicyObj) -> SpicyResult<SpicyObj> {
        // Lock order: handle.read (brief) → drop → rw.lock → drop → handle.write.
        // Never re-enter the handle map while holding `rw` (deadlocks with
        // fsync_handle / close_handle / rotate flush).
        let (rw_arc, is_local, ipc_type) = {
            let handle = self.handle.read();
            match handle.get(h) {
                Some(hd) => match hd.rw.as_ref() {
                    Some(rw) => (Arc::clone(rw), hd.is_local, hd.ipc_type),
                    None => return Err(SpicyError::InvalidHandleErr(*h)),
                },
                None => return Err(SpicyError::InvalidHandleErr(*h)),
            }
        };
        let is_local = &is_local;
        let ipc_type = &ipc_type;
        let mut rw_guard = rw_arc.lock();
        // Authoritative under the I/O mutex — fixes concurrent New→Sequence races
        // without touching the handle map while `rw` is held.
        let mut conn_type = rw_guard.conn_type;
        let rw: &mut Box<dyn ReadWrite> = &mut rw_guard.stream;
        let result: SpicyResult<SpicyObj> = (|| {
            {
                if conn_type == ConnType::Outgoing {
                    match msg {
                        SpicyObj::Symbol(_) | SpicyObj::String(_) | SpicyObj::MixedList(_) => {
                            if *ipc_type == IpcType::Q {
                                let v8 = serde6::serialize(msg)?;
                                let msg = serde6::q_message(&v8, MessageType::Sync as u8, !*is_local);
                                if let Err(e) = rw.write_all(&msg) {
                                    conn_type = ConnType::Disconnected;
                                    return Err(SpicyError::Err(e.to_string()));
                                }
                                // read response
                                let mut header = [0u8; 8];
                                rw.read_exact(&mut header)
                                    .map_err(|e| SpicyError::Err(e.to_string()))?;
                                let (message_type, len, compression_mode) =
                                    utils::decode_header6(&header)?;
                                let any = read_q_msg(rw, len - 8, compression_mode)?;
                                if message_type == MessageType::Response {
                                    Ok(any)
                                } else {
                                    Err(SpicyError::EvalErr(format!(
                                        "expected response, got {:?}",
                                        message_type
                                    )))
                                }
                            } else {
                                let v8 = serde9::serialize(msg, !*is_local)?;
                                if let Err(e) =
                                    utils::write_chili_ipc_msg(rw, &v8, MessageType::Sync)
                                {
                                    conn_type = ConnType::Disconnected;
                                    return Err(SpicyError::Err(e.to_string()));
                                }
                                let mut header = [0u8; 16];
                                rw.read_exact(&mut header)
                                    .map_err(|e| SpicyError::Err(e.to_string()))?;
                                let (message_type, len) = utils::decode_header9(&header)?;
                                let obj = read_chili_ipc_msg(rw, len)?;
                                if message_type == MessageType::Response {
                                    Ok(obj)
                                } else {
                                    Err(SpicyError::EvalErr(format!(
                                        "expected response, got {:?}",
                                        message_type
                                    )))
                                }
                            }
                        }
                        _ => Err(SpicyError::MismatchedTypeErr(
                            "sym|str|mixedList".to_owned(),
                            msg.get_type_name(),
                        )),
                    }
                } else if conn_type == ConnType::New {
                    match msg {
                        SpicyObj::Symbol(s) | SpicyObj::String(s) => {
                            writeln!(rw, "{}", s).map_err(|e| SpicyError::Err(e.to_string()))?;
                            // s + '\n'
                            conn_type = ConnType::File;
                            Ok(SpicyObj::I64(s.len() as i64))
                        }
                        SpicyObj::MixedList(_) => {
                            rw.write_all(&[255, 0, 0, 0, 0, 0, 0, 0])
                                .map_err(|e| SpicyError::Err(e.to_string()))?;
                            let bytes_vec = serde9::serialize(msg, false)?;
                            let total_len = bytes_vec.iter().map(|v| v.len()).sum::<usize>();
                            rw.write_all(&total_len.to_le_bytes())
                                .map_err(|e| SpicyError::Err(e.to_string()))?;
                            rw.write_all(
                                &(SystemTime::now()
                                    .duration_since(UNIX_EPOCH)
                                    .unwrap()
                                    .as_nanos() as u64)
                                    .to_le_bytes(),
                            )
                            .map_err(|e| SpicyError::Err(e.to_string()))?;
                            for bytes in bytes_vec {
                                rw.write_all(&bytes)
                                    .map_err(|e| SpicyError::Err(e.to_string()))?;
                            }
                            // 8 (magic) + 8 (total_len) + 8 (timestamp) + payload
                            conn_type = ConnType::Sequence;
                            Ok(SpicyObj::I64(total_len as i64))
                        }
                        _ => Err(SpicyError::MismatchedTypeErr(
                            "sym|str".to_owned(),
                            msg.get_type_name(),
                        )),
                    }
                } else if conn_type == ConnType::File {
                    match msg {
                        SpicyObj::Symbol(s) | SpicyObj::String(s) => {
                            writeln!(rw, "{}", s).map_err(|e| SpicyError::Err(e.to_string()))?;

                            Ok(SpicyObj::I64(s.len() as i64))
                        }
                        _ => Err(SpicyError::MismatchedTypeErr(
                            "sym|str".to_owned(),
                            msg.get_type_name(),
                        )),
                    }
                } else if conn_type == ConnType::Sequence {
                    match msg {
                        SpicyObj::MixedList(_) => {
                            let bytes_vec = serde9::serialize(msg, false)?;
                            let total_len = bytes_vec.iter().map(|v| v.len()).sum::<usize>();
                            rw.write_all(&total_len.to_le_bytes())
                                .map_err(|e| SpicyError::Err(e.to_string()))?;
                            rw.write_all(
                                &(SystemTime::now()
                                    .duration_since(UNIX_EPOCH)
                                    .unwrap()
                                    .as_nanos() as u64)
                                    .to_le_bytes(),
                            )
                            .map_err(|e| SpicyError::Err(e.to_string()))?;
                            for bytes in bytes_vec {
                                rw.write_all(&bytes)
                                    .map_err(|e| SpicyError::Err(e.to_string()))?;
                            }
                            // 8 (total_len) + 8 (timestamp) + payload
                            conn_type = ConnType::Sequence;
                            Ok(SpicyObj::I64(total_len as i64))
                        }
                        _ => Err(SpicyError::MismatchedTypeErr(
                            "mixedList".to_owned(),
                            msg.get_type_name(),
                        )),
                    }
                } else {
                    Err(SpicyError::EvalErr(format!(
                        "cannot sync for {:?} handle",
                        conn_type
                    )))
                }
            }
        })();
        if result.is_ok() && conn_type == ConnType::Sequence {
            rw_guard.message_count += 1;
        }
        rw_guard.conn_type = conn_type;
        drop(rw_guard);
        self.set_conn_type_if_writer(h, &rw_arc, conn_type);
        result
    }

    pub fn async_(&self, h: &i64, msg: &SpicyObj) -> SpicyResult<SpicyObj> {
        // TCP role from the map (Incoming/Outgoing/…); do not lock `rw` while
        // reading the map, and do not update the map while holding `rw`.
        let (rw_arc, is_local, ipc_type, conn_type, conn_id) = {
            let handle = self.handle.read();
            match handle.get(h) {
                Some(hd) => match hd.rw.as_ref() {
                    Some(rw) => (
                        Arc::clone(rw),
                        hd.is_local,
                        hd.ipc_type,
                        hd.conn_type,
                        hd.conn_id,
                    ),
                    None => return Err(SpicyError::InvalidHandleErr(*h)),
                },
                None => return Err(SpicyError::InvalidHandleErr(*h)),
            }
        };
        let is_local = &is_local;
        let ipc_type = &ipc_type;
        let mut disconnected = false;
        let mut rw_guard = rw_arc.lock();
        let rw: &mut Box<dyn ReadWrite> = &mut rw_guard.stream;
        let result: SpicyResult<SpicyObj> = (|| {
            if conn_type == ConnType::Outgoing {
                match msg {
                    SpicyObj::Symbol(_) | SpicyObj::String(_) | SpicyObj::MixedList(_) => {
                        if *ipc_type == IpcType::Q {
                            let v8 = serde6::serialize(msg)?;
                            let msg = serde6::q_message(&v8, MessageType::Async as u8, !*is_local);
                            if let Err(e) = rw.write_all(&msg) {
                                disconnected = true;
                                return Err(SpicyError::Err(e.to_string()));
                            }
                            return Ok(SpicyObj::Null);
                        } else {
                            let v8 = serde9::serialize(msg, !*is_local)?;
                            if let Err(e) = utils::write_chili_ipc_msg(rw, &v8, MessageType::Async)
                            {
                                disconnected = true;
                                return Err(SpicyError::Err(e.to_string()));
                            }
                            return Ok(SpicyObj::Null);
                        }
                    }
                    _ => Err(SpicyError::MismatchedTypeErr(
                        "sym|str|mixedList".to_owned(),
                        msg.get_type_name(),
                    )),
                }
            } else {
                Err(SpicyError::EvalErr(format!(
                    "cannot async for {:?} handle",
                    conn_type
                )))
            }
        })();
        drop(rw_guard);
        if disconnected {
            let _ = self.disconnect_handle_for(*h, conn_id);
        }
        result
    }

    pub fn execute(&self, h: &i64, msg: &SpicyObj) -> SpicyResult<SpicyObj> {
        if *h > 0 {
            self.sync(h, msg)
        } else {
            self.async_(&-h, msg)
        }
    }

    /// Fire-and-forget async write to any connected handle (including incoming).
    /// Unlike [`Self::async_`], does not read a response or reject incoming handles.
    pub fn reply(&self, h: &i64, msg: &SpicyObj) -> SpicyResult<SpicyObj> {
        let (rw_arc, is_local, ipc_type, conn_type, conn_id) = {
            let handle = self.handle.read();
            match handle.get(h) {
                Some(hd) => match hd.rw.as_ref() {
                    Some(rw) => (
                        Arc::clone(rw),
                        hd.is_local,
                        hd.ipc_type,
                        hd.conn_type,
                        hd.conn_id,
                    ),
                    None => return Err(SpicyError::InvalidHandleErr(*h)),
                },
                None => return Err(SpicyError::InvalidHandleErr(*h)),
            }
        };
        if conn_type == ConnType::Disconnected {
            return Err(SpicyError::Err(format!("handle {h} is disconnected")));
        }
        let is_local = &is_local;
        let ipc_type = &ipc_type;
        let mut disconnected = false;
        let mut rw_guard = rw_arc.lock();
        let rw: &mut Box<dyn ReadWrite> = &mut rw_guard.stream;
        let result: SpicyResult<SpicyObj> = (|| match msg {
            SpicyObj::Symbol(_) | SpicyObj::String(_) | SpicyObj::MixedList(_) => {
                if *ipc_type == IpcType::Q {
                    let v8 = serde6::serialize(msg)?;
                    let msg = serde6::q_message(&v8, MessageType::Async as u8, !*is_local);
                    if let Err(e) = rw.write_all(&msg) {
                        disconnected = true;
                        return Err(SpicyError::Err(e.to_string()));
                    }
                    Ok(SpicyObj::Null)
                } else {
                    let v8 = serde9::serialize(msg, !*is_local)?;
                    if let Err(e) = utils::write_chili_ipc_msg(rw, &v8, MessageType::Async) {
                        disconnected = true;
                        return Err(SpicyError::Err(e.to_string()));
                    }
                    Ok(SpicyObj::Null)
                }
            }
            _ => Err(SpicyError::MismatchedTypeErr(
                "sym|str|mixedList".to_owned(),
                msg.get_type_name(),
            )),
        })();
        drop(rw_guard);
        if disconnected {
            let _ = self.disconnect_handle_for(*h, conn_id);
        }
        result
    }

    pub fn add_subscriber(&self, topic: &str, h: i64) -> SpicyResult<()> {
        self.add_subscriber_filtered(topic, h, None)
    }

    /// Register a subscriber with an optional row filter (live immediately).
    /// Re-subscribing the same handle replaces its filter.
    pub fn add_subscriber_filtered(
        &self,
        topic: &str,
        h: i64,
        filter: Option<SubFilter>,
    ) -> SpicyResult<()> {
        self.add_subscriber_ex(topic, h, filter, true)
    }

    /// Register a subscriber. `live == false` defers broadcast until
    /// [`activate_subscribers`] — used by `.broker.subscribe` so the sync
    /// schema Response is written before any Async publish frames.
    pub fn add_subscriber_ex(
        &self,
        topic: &str,
        h: i64,
        filter: Option<SubFilter>,
        live: bool,
    ) -> SpicyResult<()> {
        let mut topic_map = self.topic_map.write();
        Self::insert_subscriber(&mut topic_map, topic, h, filter, live);
        Ok(())
    }

    fn insert_subscriber(
        topic_map: &mut HashMap<String, Vec<Subscriber>>,
        topic: &str,
        h: i64,
        filter: Option<SubFilter>,
        live: bool,
    ) {
        let subs = topic_map.entry(topic.to_owned()).or_insert(vec![]);
        match subs.iter_mut().find(|s| s.handle == h) {
            Some(existing) => {
                existing.filter = filter;
                // Never demote an already-live subscription (e.g. resubscribe).
                if live {
                    existing.live = true;
                }
            }
            None => subs.push(Subscriber {
                handle: h,
                filter,
                live,
            }),
        }
    }

    /// Register `h` as a pending subscriber on `topics` and return the replay
    /// bound (`tick[0]`) read in the same `lpt_lock` critical section.
    ///
    /// Every `lpt` that completed before this call is at or below the bound
    /// and comes from the log replay. Every `lpt` that runs after it sees the
    /// pending entry, buffers its frame for `h`, and [`activate_subscribers`]
    /// writes it after the sync Response. No frame falls between the two.
    pub fn subscribe_pending(
        &self,
        topics: &[&str],
        h: i64,
        filter: Option<SubFilter>,
    ) -> SpicyResult<i64> {
        let _gate = self.lpt_lock.lock();
        self.register_pending(topics, h, filter)
    }

    /// Atomically capture the actual log path and exclusive message bound with
    /// registration. Application counters may count rows or have arbitrary seeds.
    pub fn subscribe_pending_log(
        &self, topics: &[&str], h: i64, filter: Option<SubFilter>, log: i64,
    ) -> SpicyResult<(i64, i64, String)> {
        let _gate = self.lpt_lock.lock();
        let (writer, path) = {
            let handles = self.handle.read();
            let hd = handles.get(&log).ok_or(SpicyError::InvalidHandleErr(log))?;
            let path = hd.uri.strip_prefix("file://")
                .ok_or_else(|| SpicyError::Err("subscribeLog requires a sequence log".into()))?;
            (hd.rw.clone().ok_or(SpicyError::InvalidHandleErr(log))?, path.to_owned())
        };
        let writer = writer.lock();
        if !matches!(writer.conn_type, ConnType::New | ConnType::Sequence) {
            return Err(SpicyError::Err("subscribeLog requires a sequence log".into()));
        }
        let end = writer.message_count;
        // Keep the writer locked until registration, excluding direct log writes.
        let counter = self.register_pending(topics, h, filter)?;
        Ok((counter, end, path))
    }

    fn register_pending(&self, topics: &[&str], h: i64, filter: Option<SubFilter>) -> SpicyResult<i64> {
        {
            // Check and register under one topic_map guard. Disconnecting marks
            // the handle first and purges the topic map after, so an evaluation
            // that outlived its connection (a timed-out request still running on
            // its worker thread) either sees the handle gone here, or registers
            // and is purged — it can never leave a subscription nobody will
            // activate or remove.
            let mut topic_map = self.topic_map.write();
            let alive = self
                .handle
                .read()
                .get(&h)
                .map(|hd| hd.conn_type != ConnType::Disconnected)
                .unwrap_or(false);
            if !alive {
                return Err(SpicyError::InvalidHandleErr(h));
            }
            for topic in topics {
                Self::insert_subscriber(&mut topic_map, topic, h, filter.clone(), false);
            }
        }
        self.get_tick_count(0)
    }

    /// Mark all topic entries for `h` live so `publish` may write to them, and
    /// flush frames buffered while `h` was pending, in publish order.
    /// Call only after the subscribe sync Response is on the wire.
    ///
    /// The flush runs under the `topic_map` write guard — the same guard
    /// `publish` holds across its own writes — so a concurrent publish cannot
    /// overtake the buffered frames.
    pub fn activate_subscribers(&self, h: i64) {
        let mut topic_map = self.topic_map.write();
        for subs in topic_map.values_mut() {
            for s in subs.iter_mut() {
                if s.handle == h {
                    s.live = true;
                }
            }
        }
        let frames = self.pending_frames.lock().remove(&h).unwrap_or_default();
        if frames.is_empty() {
            return;
        }
        let lookup = {
            let handle = self.handle.read();
            Self::lookup_write_target(&handle, h)
        };
        let failed = match lookup {
            TargetLookup::Ready(conn_id, target) => frames
                .iter()
                .any(|bytes| !self.write_frame(h, &target, bytes))
                .then_some(conn_id),
            TargetLookup::Failed(conn_id) => Some(conn_id),
            TargetLookup::Disconnected | TargetLookup::Stale => {
                debug!(
                    "handle {} gone before activation, dropping {} buffered frame(s)",
                    h,
                    frames.len()
                );
                None
            }
        };
        drop(topic_map);
        if let Some(conn_id) = failed {
            self.shed_subscribers(&[(h, conn_id)]);
        }
    }

    /// Drop not-yet-live subscriptions for `h` (failed subscribe sync) and
    /// any frames buffered for it.
    pub fn drop_pending_subscribers(&self, h: i64) {
        let mut topic_map = self.topic_map.write();
        for subs in topic_map.values_mut() {
            subs.retain(|s| s.handle != h || s.live);
        }
        self.pending_frames.lock().remove(&h);
    }

    /// Number of frames buffered for a pending handle (introspection / tests).
    pub fn pending_frame_count(&self, h: i64) -> usize {
        let _topic_map = self.topic_map.read();
        self.pending_frames
            .lock()
            .get(&h)
            .map(|v| v.len())
            .unwrap_or(0)
    }

    pub fn remove_subscriber(&self, topic: &str, h: i64) -> SpicyResult<()> {
        let mut topic_map = self.topic_map.write();
        topic_map
            .entry(topic.to_owned())
            .or_insert(vec![])
            .retain(|s| s.handle != h);
        Ok(())
    }

    /// Keep rows whose `column` is in `filter.values`, or return the full frame
    /// if the message is not a DataFrame or the column is missing.
    fn filtered_message(message: &SpicyObj, filter: &SubFilter) -> SpicyObj {
        let SpicyObj::DataFrame(df) = message else {
            return message.clone();
        };
        if df.column(&filter.column).is_err() {
            warn!(
                "filtered subscribe: column '{}' not in published frame; sending unfiltered",
                filter.column
            );
            return message.clone();
        }
        let allowed: Vec<&str> = filter.values.iter().map(|s| s.as_str()).collect();
        let mask = Series::new("__sub_filter__".into(), allowed);
        // Cast to String in the predicate only; original column dtype is preserved.
        match df
            .clone()
            .lazy()
            .filter(
                col(&filter.column)
                    .cast(DataType::String)
                    .is_in(lit(mask).implode(false), false),
            )
            .collect()
        {
            Ok(filtered) => SpicyObj::DataFrame(filtered),
            Err(e) => {
                warn!(
                    "filtered subscribe failed on column '{}' ({}); sending unfiltered",
                    filter.column, e
                );
                message.clone()
            }
        }
    }

    /// Broadcast `message` to subscribers on `table`, applying per-handle filters.
    /// Each distinct filter is serialized once and shared across matching handles.
    pub fn publish(
        &self,
        upd_name: &SpicyObj,
        table_obj: &SpicyObj,
        table: &str,
        message: &SpicyObj,
    ) -> SpicyResult<()> {
        let mut topic_map = self.topic_map.write();
        let (subscribers, pending): (Vec<Subscriber>, Vec<Subscriber>) =
            match topic_map.get(table) {
                Some(subscribers) => subscribers.iter().cloned().partition(|s| s.live),
                None => {
                    debug!("no subscribers for table '{}', skip publish", table);
                    return Ok(());
                }
            };

        if subscribers.is_empty() && pending.is_empty() {
            debug!("no subscribers for table '{}', skip publish", table);
            return Ok(());
        }

        // One serialization per distinct filter (plus one for unfiltered),
        // flattened into a single buffer: one heap allocation per queued frame.
        let serialize_frame = |frame_msg: &SpicyObj| -> SpicyResult<Vec<Vec<u8>>> {
            let chunks = serde9::serialize(
                &SpicyObj::MixedList(vec![upd_name.clone(), table_obj.clone(), frame_msg.clone()]),
                false,
            )?;
            Ok(vec![chunks.concat()])
        };
        let mut payload_cache: HashMap<Option<String>, Vec<Vec<u8>>> = HashMap::new();
        let mut filter_by_key: HashMap<String, SubFilter> = HashMap::new();
        for sub in subscribers.iter().chain(pending.iter()) {
            let cache_key = sub.filter.as_ref().map(|f| f.key.clone());
            if let Some(f) = &sub.filter {
                filter_by_key
                    .entry(f.key.clone())
                    .or_insert_with(|| f.clone());
            }
            if !payload_cache.contains_key(&cache_key) {
                let frame_msg = match &sub.filter {
                    None => message.clone(),
                    Some(f) => Self::filtered_message(message, f),
                };
                payload_cache.insert(cache_key, serialize_frame(&frame_msg)?);
            }
        }

        #[allow(clippy::type_complexity)]
        let mut targets = Vec::new();
        let mut failed = Vec::new();
        let mut stale_subscribers: Vec<i64> = Vec::new();
        {
            let handle = self.handle.read();
            for sub in &subscribers {
                let subscriber = sub.handle;
                let cache_key = sub.filter.as_ref().map(|f| f.key.clone());
                match Self::lookup_write_target(&handle, subscriber) {
                    TargetLookup::Ready(conn_id, target) => {
                        targets.push((subscriber, conn_id, target, cache_key))
                    }
                    // Dead subscriber: drop it rather than serialize for it forever.
                    TargetLookup::Disconnected => stale_subscribers.push(subscriber),
                    TargetLookup::Failed(conn_id) => failed.push((subscriber, conn_id)),
                    TargetLookup::Stale => stale_subscribers.push(subscriber),
                }
            }
            // Pending handshake: buffer the frame; activate_subscribers writes
            // it after the sync Response. Bounded by the frame / byte bounds
            // when set (no grace: the handshake window is short).
            if !pending.is_empty() {
                let queue_max = self
                    .subscriber_queue_max
                    .load(std::sync::atomic::Ordering::Relaxed);
                let max_bytes = self
                    .subscriber_queue_max_bytes
                    .load(std::sync::atomic::Ordering::Relaxed);
                let mut pending_frames = self.pending_frames.lock();
                for sub in &pending {
                    let subscriber = sub.handle;
                    let Some(hd) = handle
                        .get(&subscriber)
                        .filter(|hd| hd.conn_type != ConnType::Disconnected)
                    else {
                        // Peer left mid-handshake; nothing will activate it.
                        pending_frames.remove(&subscriber);
                        stale_subscribers.push(subscriber);
                        continue;
                    };
                    let cache_key = sub.filter.as_ref().map(|f| f.key.clone());
                    let bytes = payload_cache.get(&cache_key).expect("payload cached above");
                    let buf = pending_frames.entry(subscriber).or_default();
                    let over_frames = queue_max > 0 && buf.len() >= queue_max as usize;
                    let over_bytes = max_bytes > 0 && {
                        let held: usize = buf.iter().flatten().map(Vec::len).sum();
                        (held + bytes.iter().map(Vec::len).sum::<usize>()) as i64 > max_bytes
                    };
                    if over_frames || over_bytes {
                        warn!(
                            "subscriber {} pending-handshake buffer over bound (slow handshake), shedding",
                            subscriber
                        );
                        pending_frames.remove(&subscriber);
                        failed.push((subscriber, hd.conn_id));
                        continue;
                    }
                    buf.push(bytes.clone());
                }
            }
        }
        for (subscriber, conn_id, target, cache_key) in targets {
            let bytes = payload_cache.get(&cache_key).expect("payload cached above");
            if !self.write_frame(subscriber, &target, bytes) {
                failed.push((subscriber, conn_id));
            }
        }
        if !stale_subscribers.is_empty()
            && let Some(subs) = topic_map.get_mut(table)
        {
            subs.retain(|s| !stale_subscribers.contains(&s.handle));
        }
        drop(topic_map);
        self.shed_subscribers(&failed);
        Ok(())
    }

    /// Resolve the outbound target for `subscriber` under the handle-map guard.
    fn lookup_write_target(handle: &IndexMap<i64, Handle>, subscriber: i64) -> TargetLookup {
        let Some(v) = handle.get(&subscriber) else {
            warn!(
                "subscriber {} is not found, removing from topic map",
                subscriber
            );
            return TargetLookup::Stale;
        };
        if v.conn_type == ConnType::Disconnected {
            return TargetLookup::Disconnected;
        }
        if let Some(q) = v.queued.as_ref() {
            if q.disconnected.load(std::sync::atomic::Ordering::Relaxed) {
                TargetLookup::Failed(v.conn_id)
            } else {
                TargetLookup::Ready(v.conn_id, WriteTarget::Queued(q.clone()))
            }
        } else {
            match v.rw.as_ref() {
                Some(rw) => TargetLookup::Ready(v.conn_id, WriteTarget::Direct(Arc::clone(rw))),
                None => {
                    warn!("handle {} is disconnected", subscriber);
                    TargetLookup::Failed(v.conn_id)
                }
            }
        }
    }

    /// Write one Async frame to `target`. Returns `false` when the subscriber
    /// must be shed (write error, queue over bound past grace, or writer thread gone).
    fn write_frame(&self, subscriber: i64, target: &WriteTarget, bytes: &[Vec<u8>]) -> bool {
        match target {
            WriteTarget::Direct(rw_arc) => {
                let mut rw = rw_arc.lock();
                if let Err(e) =
                    crate::write_chili_ipc_msg(&mut *rw.stream, bytes, MessageType::Async)
                {
                    warn!(
                        "failed to write to handle {} - err {}, disconnecting...",
                        subscriber, e
                    );
                    return false;
                }
                true
            }
            WriteTarget::Queued(q) => {
                let len: usize = bytes.iter().map(Vec::len).sum();
                if q
                    .sender
                    .send(Outbound::Chili(bytes.to_vec(), MessageType::Async))
                    .is_err()
                {
                    warn!("subscriber {} writer thread gone, shedding", subscriber);
                    return false;
                }
                q.depth.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                q.bytes
                    .fetch_add(len as i64, std::sync::atomic::Ordering::Relaxed);
                if self.queue_over_bound(subscriber, q) {
                    q.disconnected
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                    return false;
                }
                true
            }
        }
    }

    /// Write a reply on connection `h` through the same serialized path as
    /// `publish`: the queued writer thread when there is one (so a subscribe
    /// Response, the frames buffered behind it, and live frames keep their
    /// order), else the handle's `rw` mutex.
    pub fn write_reply(&self, h: i64, msg: Outbound) -> Result<(), ReplyError> {
        self.write_reply_for(h, None, msg)
    }

    pub(crate) fn write_reply_for(
        &self,
        h: i64,
        conn_id: Option<u64>,
        msg: Outbound,
    ) -> Result<(), ReplyError> {
        let target = {
            let handle = self.handle.read();
            match handle
                .get(&h)
                .filter(|hd| conn_id.is_none_or(|id| id == hd.conn_id))
            {
                Some(v) => match (v.queued.as_ref(), v.rw.as_ref()) {
                    (Some(q), _) => Some(WriteTarget::Queued(q.clone())),
                    (None, Some(rw)) => Some(WriteTarget::Direct(Arc::clone(rw))),
                    (None, None) => None,
                },
                None => None,
            }
        };
        match target {
            Some(WriteTarget::Queued(q)) => {
                let len = msg.byte_len() as i64;
                q.sender.send(msg).map_err(|_| {
                    ReplyError::Io(std::io::Error::new(
                        std::io::ErrorKind::BrokenPipe,
                        "subscriber writer thread gone",
                    ))
                })?;
                q.depth.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                q.bytes.fetch_add(len, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            Some(WriteTarget::Direct(rw_arc)) => {
                let mut rw = rw_arc.lock();
                msg.write_to(&mut *rw.stream).map_err(ReplyError::Io)
            }
            None => Err(ReplyError::NoWriter(msg)),
        }
    }

    /// Queue bound policy, evaluated after each enqueue. Over a frame or byte
    /// bound: shed at once when `subscriber_queue_grace_ms` is 0, otherwise
    /// only once the queue has stayed over a bound for that long. Back under a
    /// bound resets the clock.
    fn queue_over_bound(&self, subscriber: i64, q: &QueuedWriter) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let max_frames = self.subscriber_queue_max.load(Relaxed);
        let max_bytes = self.subscriber_queue_max_bytes.load(Relaxed);
        let depth = q.depth.load(Relaxed);
        let bytes = q.bytes.load(Relaxed);
        // This frame found the queue empty: the writer drained whatever built
        // up before, so an earlier over-bound episode is over. Without this a
        // stale clock from minutes ago would shed a healthy subscriber at once
        // the next time one large frame crosses the byte bound.
        if depth <= 1 {
            q.over_since_ms.store(0, Relaxed);
        }
        let over = (max_frames > 0 && depth > max_frames) || (max_bytes > 0 && bytes > max_bytes);
        if !over {
            q.over_since_ms.store(0, Relaxed);
            return false;
        }
        let grace = self.subscriber_queue_grace_ms.load(Relaxed);
        let now = unix_millis();
        let since = q.over_since_ms.load(Relaxed);
        if grace > 0 && since == 0 {
            q.over_since_ms.store(now, Relaxed);
            return false;
        }
        if grace > 0 && now - since < grace {
            return false;
        }
        warn!(
            "subscriber {} outbound queue over bound ({} frames / {} bytes; bounds {} / {}) for {} ms (slow consumer), shedding",
            subscriber,
            depth,
            bytes,
            max_frames,
            max_bytes,
            if since == 0 { 0 } else { now - since }
        );
        true
    }

    /// Mark `failed` subscriber handles disconnected and shut their sockets.
    /// Must not be called while holding `topic_map` (takes the handle write guard).
    fn shed_subscribers(&self, failed: &[(i64, u64)]) {
        if failed.is_empty() {
            return;
        }
        let mut handle = self.handle.write();
        for (subscriber, conn_id) in failed {
            if let Some(hd) = handle.get_mut(subscriber)
                && hd.conn_id == *conn_id
            {
                hd.conn_type = ConnType::Disconnected;
                if let Some(s) = hd.shutdown_handle.as_ref() {
                    let _ = s.shutdown(std::net::Shutdown::Both);
                }
                // Drop the sender so the writer thread exits and closes its socket.
                if let Some(q) = hd.queued.take() {
                    q.disconnected
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
    }

    pub fn signal_eod(&self, args: &SpicyObj) -> SpicyResult<()> {
        // Sprint 17 — broadcast EOD via the same Async fire-and-forget
        // path as `EngineState::publish` (the broker `upd` path).
        //
        // The previous implementation called `self.sync(&h, args)` which
        // routed through `sync()`'s match on conn_type — and `sync()`'s
        // match has no `Publishing` arm, so every `signal_eod` call
        // returned `EvalErr("cannot sync for Publishing handle")` and
        // immediately disconnected the subscriber, completely
        // suppressing the EOD broadcast. Bug surfaced by mdata wishlist
        // P1 + Sprint 17 Part A.2 acceptance test
        // (`test_subscriber_eod_dispatch.py`).
        //
        // The fix: serialize the message once, then write it directly to
        // each Publishing handle's TCP socket via
        // `write_chili_ipc_msg(rw, &bytes, MessageType::Async)` — same
        // contract as `state.publish`. The subscriber's
        // `handle_chili_conn` loop reads it and dispatches via
        // `state.eval` → `eval_op` → looks up the symbol head (`eod`)
        // and invokes it as a function.
        let bytes = serde9::serialize(args, false)?;
        let mut targets = Vec::new();
        let mut failed = Vec::new();
        {
            let handle = self.handle.read();
            for (h, v) in handle.iter() {
                if v.conn_type != ConnType::Publishing {
                    continue;
                }
                if let Some(q) = v.queued.as_ref() {
                    if q.disconnected.load(std::sync::atomic::Ordering::Relaxed) {
                        failed.push((*h, v.conn_id));
                    } else {
                        targets.push((*h, v.conn_id, WriteTarget::Queued(q.clone())));
                    }
                } else {
                    match v.rw.as_ref() {
                        Some(rw) => {
                            targets.push((*h, v.conn_id, WriteTarget::Direct(Arc::clone(rw))))
                        }
                        None => {
                            warn!("handle {} is disconnected (no rw), removing", h);
                            failed.push((*h, v.conn_id));
                        }
                    }
                }
            }
        }
        let bytes = vec![bytes.concat()];
        for (h, conn_id, target) in targets {
            if !self.write_frame(h, &target, &bytes) {
                failed.push((h, conn_id));
            }
        }
        self.shed_subscribers(&failed);
        Ok(())
    }

    pub fn handle_subscriber(&self, h: &i64) -> SpicyResult<()> {
        let queue_max = self
            .subscriber_queue_max
            .load(std::sync::atomic::Ordering::Relaxed);
        let mut handles = self.handle.write();
        let handle = handles.get_mut(h).ok_or(SpicyError::InvalidHandleErr(*h))?;

        if handle.conn_type == ConnType::Publishing {
            return Ok(());
        }

        if handle.conn_type != ConnType::Incoming {
            return Err(SpicyError::Err(format!(
                "requires an incoming connection for publishing, got {:?}",
                handle.conn_type
            )));
        }

        handle.conn_type = ConnType::Publishing;

        // `< 0`: legacy direct blocking write on the publishing thread.
        if queue_max >= 0 {
            let rw_arc = handle.rw.take().ok_or_else(|| {
                SpicyError::Err("subscriber handle has no write socket to queue".into())
            })?;
            let rw_box = match Arc::try_unwrap(rw_arc) {
                Ok(m) => m.into_inner().stream,
                Err(arc) => {
                    // An in-flight sync/async on this handle still holds the
                    // writer: keep the direct path rather than fail the subscribe.
                    warn!(
                        "handle {} writer still shared; subscriber stays on the direct write path",
                        h
                    );
                    handle.rw = Some(arc);
                    return Ok(());
                }
            };
            let shutdown_dup = handle
                .shutdown_handle
                .as_ref()
                .and_then(|s| s.try_clone().ok());
            let disconnected = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let depth = Arc::new(std::sync::atomic::AtomicI64::new(0));
            let bytes = Arc::new(std::sync::atomic::AtomicI64::new(0));
            let (sender, receiver) = std::sync::mpsc::channel::<Outbound>();
            let writer_disc = Arc::clone(&disconnected);
            let writer_depth = Arc::clone(&depth);
            let writer_bytes = Arc::clone(&bytes);
            let writer_h = *h;
            thread::spawn(move || {
                let mut rw_box = rw_box;
                while let Ok(frame) = receiver.recv() {
                    if writer_disc.load(std::sync::atomic::Ordering::Relaxed) {
                        break;
                    }
                    let write_res = frame.write_to(&mut *rw_box);
                    writer_depth.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    let len = frame.byte_len();
                    writer_bytes.fetch_sub(len as i64, std::sync::atomic::Ordering::Relaxed);
                    if let Err(e) = write_res {
                        warn!(
                            "subscriber-queue writer for handle {} failed to write ({}), shedding",
                            writer_h, e
                        );
                        writer_disc.store(true, std::sync::atomic::Ordering::Relaxed);
                        if let Some(s) = shutdown_dup.as_ref() {
                            let _ = s.shutdown(std::net::Shutdown::Both);
                        }
                        break;
                    }
                }
            });
            handle.queued = Some(QueuedWriter {
                sender,
                disconnected,
                depth,
                bytes,
                over_since_ms: Arc::new(std::sync::atomic::AtomicI64::new(0)),
            });
        }

        Ok(())
    }

    /// Apply frames parked by a holding subscriber handle, in arrival order,
    /// then switch it live. Returns the number of frames processed. The reader
    /// thread waits on the hold mutex meanwhile, so no live frame can be
    /// evaluated ahead of a parked one. Apply errors go to the bad-msg hook
    /// and do not stop the drain. If the connection closes before all frames
    /// are admitted, discard the rest and report how many were discarded.
    pub fn release_held(&self, h: i64) -> SpicyResult<i64> {
        let (hold, conn_id, _slot) = {
            let handles = self.handle.read();
            handles.get(&h).and_then(|hd| {
                hd.hold
                    .as_ref()
                    .map(|hold| (Arc::clone(hold), hd.conn_id, Arc::clone(&hd.slot)))
            })
        }
        .ok_or_else(|| SpicyError::Err(format!("handle {} is not a holding subscriber", h)))?;
        let mut st = hold.lock();
        let frames = std::mem::take(&mut st.frames);
        let total = frames.len();
        let mut processed = 0;
        for frame in frames {
            let mut stack = Stack::new(None, 0, h, &self.user);
            let Some(result) = self
                .eval_with_pre_hook_if(&mut stack, &frame, "", || self.is_conn_live(h, conn_id))
            else {
                break;
            };
            processed += 1;
            if let Err(err) = result {
                let msg = err.to_string();
                error!("failed to apply held message on handle {}: {}", h, msg);
                self.fire_on_bad_msg_hook(h, &msg, None);
            }
        }
        st.holding = false;
        if processed < total {
            let discarded = total - processed;
            // Preserve the documented count suffix for clients that read it.
            return Err(SpicyError::Err(format!(
                "handle {h} disconnected during held-frame release (processed {processed}, discarded {discarded})"
            )));
        }
        Ok(processed as i64)
    }

    /// Frames currently parked for a holding handle (0 when not holding).
    pub fn held_frame_count(&self, h: i64) -> usize {
        let hold = {
            let handles = self.handle.read();
            handles.get(&h).and_then(|hd| hd.hold.clone())
        };
        hold.map(|a| a.lock().frames.len()).unwrap_or(0)
    }

    pub fn list_topic_map(&self) -> SpicyResult<DataFrame> {
        let topic_map = self.topic_map.read();
        let mut topics = Vec::new();
        let mut subscribers: Vec<i64> = Vec::new();
        let mut offsets: Vec<i32> = Vec::with_capacity(topic_map.len() + 1);
        offsets.push(0);
        let mut offset = 0;
        for (topic, handles) in topic_map.iter() {
            topics.push(topic.clone());
            subscribers.extend(handles.iter().map(|s| s.handle));
            offset += handles.len();
            offsets.push(offset as i32);
        }
        let series = Series::from_arrow(
            "subscribers".into(),
            ListArray::new(
                ArrowDataType::List(Box::new(ArrowField::new(
                    "subscribers".into(),
                    ArrowDataType::Int64,
                    true,
                ))),
                OffsetsBuffer::<i32>::try_from(offsets).unwrap(),
                Int64Array::from_vec(subscribers).boxed(),
                None,
            )
            .boxed(),
        )
        .unwrap();
        DataFrame::new(
            topics.len(),
            vec![Column::new("topic".into(), topics), series.into()],
        )
        .map_err(|e| SpicyError::EvalErr(e.to_string()))
    }

    pub fn get_source(&self, index: usize) -> SpicyResult<(String, String)> {
        let source = self.source.read();
        Ok(source
            .get_index(index)
            .cloned()
            .unwrap_or(("".to_owned(), "".to_owned())))
    }

    pub fn set_source(&self, path: &str, src: &str) -> SpicyResult<usize> {
        // Only explicitly registered sources and imports need durable ids.
        Ok(self
            .source
            .write()
            .insert_full((path.to_owned(), src.to_owned()))
            .0)
    }

    pub fn parse(&self, path: &str, source: &str) -> Result<Vec<AstNode>, SpicyError> {
        // Transient queries borrow their source during eval. Retained functions
        // own their bodies, so evicting a cached AST cannot invalidate a trace.
        let cache_key = (path.to_string(), source.to_string());

        // Fast path: cache hit
        {
            let mut cache = self.parse_cache.lock();
            if let Some(ast) = cache.get(&cache_key) {
                return Ok((**ast).clone());
            }
        }
        // (lock dropped here)

        let language_path = if !path.is_empty() {
            path
        } else if self.repl_lang == Language::Chili {
            "repl.chi"
        } else {
            "repl.pep"
        };
        let parsed = parse(source, 0, language_path)?;

        let arc = Arc::new(parsed.clone());
        {
            let mut cache = self.parse_cache.lock();
            cache.put(cache_key, arc);
        }
        Ok(parsed)
    }

    /// Returns the current parse cache size (mostly for tests / observability).
    pub fn parse_cache_len(&self) -> usize {
        self.parse_cache.lock().len()
    }

    pub fn parse_raw_fn(&self, fn_body: &str, lang: Language) -> Result<Vec<AstNode>, SpicyError> {
        if lang == Language::Chili {
            parse(fn_body, 0, "repl.chi")
        } else {
            parse(fn_body, 0, "repl.pep")
        }
    }

    pub fn eval_ast(
        &self,
        nodes: Vec<AstNode>,
        src_path: &str,
        src: &str,
    ) -> SpicyResult<SpicyObj> {
        let src_path = if src_path.is_empty() {
            None
        } else {
            Some(src_path.to_owned())
        };
        let mut stack = Stack::new(src_path, 0, 0, "");
        let mut obj = SpicyObj::Null;
        for node in nodes {
            obj = eval_by_node(self, &mut stack, &node, src, None)?;
        }
        Ok(obj)
    }

    pub fn import_source_path(&self, relative_src_path: &str, path: &str) -> SpicyResult<SpicyObj> {
        #[cfg(target_os = "windows")]
        let full_path = {
            let is_pkg_import = path.starts_with('@')
                || path
                    .chars()
                    .next()
                    .map(|c| c.is_alphabetic())
                    .unwrap_or(false);
            if is_pkg_import {
                self.resolve_package_import(path)?
            } else {
                let is_windows_full_path = path.chars().nth(1).unwrap_or(' ') == ':';
                if !path.starts_with(".") && !is_windows_full_path {
                    return Err(SpicyError::EvalErr(format!(
                        "invalid path '{}', expected absolute or relative path, start with '/' or '.'",
                        path
                    )));
                }
                let path = &path.replace("/", "\\");
                if relative_src_path.is_empty() {
                    fs::canonicalize(path).map_err(|e| {
                        SpicyError::EvalErr(format!("failed to locate '{}', {}", path, e))
                    })?
                } else {
                    let relative_path = PathBuf::from(relative_src_path);
                    match relative_path.parent() {
                        Some(base_path) if path.starts_with(".") => {
                            let full_path = base_path.join(path);
                            fs::canonicalize(&full_path).map_err(|e| {
                                SpicyError::EvalErr(format!(
                                    "failed to locate '{}', {}",
                                    full_path.display(),
                                    e
                                ))
                            })?
                        }
                        _ => fs::canonicalize(path).map_err(|e| {
                            SpicyError::EvalErr(format!("failed to locate '{}', {}", path, e))
                        })?,
                    }
                }
            } // else (non-package path)
        };

        #[cfg(not(target_os = "windows"))]
        let full_path = {
            let is_pkg_import = path.starts_with('@')
                || path
                    .chars()
                    .next()
                    .map(|c| c.is_alphabetic())
                    .unwrap_or(false);
            if is_pkg_import {
                self.resolve_package_import(path)?
            } else {
                if !path.starts_with("/") && !path.starts_with(".") {
                    return Err(SpicyError::EvalErr(format!(
                        "invalid path '{}', expected absolute or relative path, start with '/' or '.'",
                        path
                    )));
                }
                if relative_src_path.is_empty() {
                    fs::canonicalize(path).map_err(|e| {
                        SpicyError::EvalErr(format!("failed to locate '{}', {}", path, e))
                    })?
                } else {
                    let relative_path = PathBuf::from(relative_src_path);
                    match relative_path.parent() {
                        Some(base_path) if path.starts_with(".") => {
                            let full_path = base_path.join(path);
                            fs::canonicalize(&full_path).map_err(|e| {
                                SpicyError::EvalErr(format!(
                                    "failed to locate '{}', {}",
                                    full_path.display(),
                                    e
                                ))
                            })?
                        }
                        _ => fs::canonicalize(path).map_err(|e| {
                            SpicyError::EvalErr(format!("failed to locate '{}', {}", path, e))
                        })?,
                    }
                }
            } // else (non-package path)
        };

        let full_path = full_path.to_string_lossy().to_string();

        let src = fs::read_to_string(&full_path)
            .map_err(|e| SpicyError::EvalErr(format!("failed to read '{}', {}", &full_path, e)))?;

        let source_id = self.set_source(&full_path, &src)?;
        {
            let mut imports = self.imports.lock();
            match imports.get(&source_id) {
                Some(ImportStatus::Loaded) => {
                    info!("source '{}' already loaded", full_path);
                    return Ok(SpicyObj::Null);
                }
                Some(ImportStatus::Loading(owner)) if *owner == thread::current().id() => {
                    // A recursive import on this thread: retain circular-import protection.
                    return Ok(SpicyObj::Null);
                }
                Some(ImportStatus::Loading(_)) => {
                    // Do not report success while another thread may still fail.
                    return Err(SpicyError::EvalErr(format!(
                        "source '{}' import already in progress on another thread",
                        full_path
                    )));
                }
                None => {
                    imports.insert(source_id, ImportStatus::Loading(thread::current().id()));
                }
            }
        }
        // Release the import lock before parsing/evaluation, which may import other files.
        let mut guard = ImportGuard {
            imports: &self.imports,
            source_id,
            succeeded: false,
        };

        debug!("loading '{}'", full_path);
        let nodes = self
            .parse(&full_path, &src)
            .map_err(|e| SpicyError::Err(format!("failed to parse '{}'\n{}", full_path, e)))?;

        let result = self
            .eval_ast(nodes, &full_path, &src)
            .map_err(|e| SpicyError::EvalErr(format!("'{}'\n{}", full_path, e)));
        guard.succeeded = result.is_ok();
        result
    }

    /// Resolve a package import path to an absolute file path.
    ///
    /// Package imports start with `@` (scoped) or an alphabetic character (unscoped):
    ///   - `@scope/dep-name/module` → `$CHIZPATH/@scope/dep-name/<version>/src/module.{chi,pep}`
    ///   - `dep-name/module`        → `$CHIZPATH/dep-name/<version>/src/module.{chi,pep}`
    ///
    /// The version is determined from `chiz_index.json` (local) or `$CHIZPATH/.index` (global).
    /// File extension order is determined by the current language setting.
    pub fn resolve_package_import(&self, path: &str) -> SpicyResult<PathBuf> {
        // Parse package name and module path
        let (pkg_name, module_path) = if path.starts_with('@') {
            // Scoped: @scope/dep-name/module/path
            let parts: Vec<&str> = path.splitn(3, '/').collect();
            if parts.len() < 3 {
                return Err(SpicyError::EvalErr(format!(
                    "invalid package import '{}', expected '@scope/pkg-name/module'",
                    path
                )));
            }
            (format!("{}/{}", parts[0], parts[1]), parts[2].to_string())
        } else {
            // Unscoped: dep-name/module/path
            let parts: Vec<&str> = path.splitn(2, '/').collect();
            if parts.len() < 2 {
                return Err(SpicyError::EvalErr(format!(
                    "invalid package import '{}', expected 'pkg-name/module'",
                    path
                )));
            }
            (parts[0].to_string(), parts[1].to_string())
        };

        // Resolve CHIZPATH (env var or ~/chiz)
        let chiz_root = env::var("CHIZPATH").map(PathBuf::from).unwrap_or_else(|_| {
            PathBuf::from(env::var("HOME").unwrap_or_else(|_| "/root".to_string())).join("chiz")
        });

        // Look up version from local chiz_index.json or global index
        let version = self.resolve_package_version(&pkg_name, &chiz_root)?;

        // Build candidate paths based on current language setting
        let base = chiz_root.join(&pkg_name).join(&version).join("src");
        let (primary_ext, secondary_ext) = match self.repl_lang {
            Language::Chili => ("chi", "pep"),
            Language::Pepper => ("pep", "chi"),
        };

        let primary_path = base.join(format!("{}.{}", module_path, primary_ext));
        let secondary_path = base.join(format!("{}.{}", module_path, secondary_ext));

        if primary_path.exists() {
            Ok(primary_path)
        } else if secondary_path.exists() {
            Ok(secondary_path)
        } else {
            Err(SpicyError::EvalErr(format!(
                "package module not found: '{}'\n  tried: {}\n  tried: {}",
                path,
                primary_path.display(),
                secondary_path.display()
            )))
        }
    }

    /// Resolve the installed version of a package by checking:
    /// 1. Local `chiz_index.json` in the current working directory
    /// 2. Global `$CHIZPATH/.index`
    ///
    /// Returns the version string, or "latest" as a fallback.
    pub fn resolve_package_version(&self, pkg_name: &str, chiz_root: &Path) -> SpicyResult<String> {
        // Try local chiz_index.json first
        let local_index_path = PathBuf::from("chiz_index.json");
        if local_index_path.exists()
            && let Ok(content) = fs::read_to_string(&local_index_path)
            && let Ok(index) = serde_json::from_str::<HashMap<String, serde_json::Value>>(&content)
            && let Some(entry) = index.get(pkg_name)
            && let Some(version) = entry["version"].as_str()
        {
            return Ok(version.to_string());
        }

        // Try global index at $CHIZPATH/.index
        let global_index_path = chiz_root.join(".index");
        if global_index_path.exists()
            && let Ok(content) = fs::read_to_string(&global_index_path)
            && let Ok(index) = serde_json::from_str::<HashMap<String, serde_json::Value>>(&content)
        {
            // Global index keys are "pkg-name@version"
            for (key, value) in &index {
                if key.starts_with(pkg_name)
                    && key[pkg_name.len()..].starts_with('@')
                    && let Some(version) = value["version"].as_str()
                {
                    return Ok(version.to_string());
                }
            }
        }

        Err(SpicyError::EvalErr(format!(
            "package '{}' not found in chiz_index.json or global index",
            pkg_name
        )))
    }

    pub fn eval(
        &self,
        stack: &mut Stack,
        args: &SpicyObj,
        src_path: &str,
    ) -> SpicyResult<SpicyObj> {
        match args {
            SpicyObj::String(source) => {
                let nodes = self
                    .parse(src_path, source)
                    .map_err(|e| SpicyError::EvalErr(e.to_string()))?;
                self.eval_ast(nodes, src_path, source)
            }
            SpicyObj::MixedList(_) if args.size() == 0 => Ok(SpicyObj::Null),
            SpicyObj::Series(_) if args.is_syms() || args.is_str_or_strs() => {
                let args = args.as_vec().unwrap();
                eval_op(self, stack, &[&SpicyObj::MixedList(args)])
            }
            SpicyObj::MixedList(_) | SpicyObj::Symbol(_) => eval_op(self, stack, &[args]),
            _ => Err(SpicyError::EvalErr(format!(
                "Unable to eval '{}'",
                args.get_type_name()
            ))),
        }
    }

    pub fn fn_call(&self, func: &str, args: &[&SpicyObj]) -> SpicyResult<SpicyObj> {
        self.fn_call_inner(func, args, false)
    }

    /// Host calls must supply exactly the function's remaining arguments.
    /// Named IPC handles retain their existing call behavior.
    pub fn fn_call_exact(&self, func: &str, args: &[&SpicyObj]) -> SpicyResult<SpicyObj> {
        self.fn_call_inner(func, args, true)
    }

    fn fn_call_inner(
        &self,
        func: &str,
        args: &[&SpicyObj],
        exact: bool,
    ) -> SpicyResult<SpicyObj> {
        let func = self.get_var(func)?;
        let mut stack = Stack::new(None, 0, 0, "");
        match func {
            SpicyObj::Fn(f) => {
                if exact && args.len() != f.arg_num {
                    return Err(SpicyError::MismatchedArgNumErr(f.arg_num, args.len()));
                }
                eval_fn_call(self, &mut stack, &f, &args.to_vec())
            }
            SpicyObj::I64(_) => eval_call(self, &mut stack, &func, &args.to_vec(), &None, ""),
            _ => Err(SpicyError::EvalErr(format!(
                "Not able to call '{}'",
                func.get_type_name()
            ))),
        }
    }

    pub fn get_par_df(&self, name: &str) -> SpicyResult<PartitionedDataFrame> {
        let par_df = self.par_df.read();
        match par_df.get(name) {
            Some(p) => Ok(p.clone()),
            None => Err(SpicyError::Err(format!(
                "partitioned table '{}' not found",
                name
            ))),
        }
    }

    pub fn clear_par_df(&self) -> SpicyResult<()> {
        let mut par_df = self.par_df.write();
        par_df.clear();
        Ok(())
    }

    pub fn par_df_count(&self) -> usize {
        self.par_df.read().len()
    }

    pub fn load_par_df(&self, path: &str) -> SpicyResult<()> {
        // Two-phase load:
        //   1. (outside lock) recursively enumerate table entries; build each
        //      PartitionedDataFrame in parallel via rayon; read the schema
        //      sentinel for each table at the same time so queries that miss
        //      a partition never re-open the schema file (Proposal J).
        //   2. (inside lock) acquire the par_df write lock exactly once and
        //      extend the map. This shrinks the lock window from "entire
        //      directory traversal" to "one atomic HashMap::extend", so
        //      concurrent readers are no longer blocked during reload.

        // Phase 1a: recursively collect table entries. We traverse
        // subdirectories until we hit one whose first file starts with a
        // digit (partition data). Intermediate directory names are joined
        // with '.' to form the qualified table name, e.g.
        //   /path/sub1/table → sub1.table
        let root = fs::canonicalize(path).map_err(|e| SpicyError::OsErr(e.to_string()))?;
        let mut entries: Vec<(PathBuf, String, bool)> = Vec::new();
        Self::collect_table_entries(&root, &[], &mut entries)?;

        // Phase 1b: build each PartitionedDataFrame in parallel. Each table
        // is independent so rayon `par_iter` is safe and gives roughly Nx
        // speedup on multi-table HDBs (Proposal C).
        let new_entries: Vec<(String, PartitionedDataFrame)> = entries
            .par_iter()
            .filter_map(|(table_path, table_name, is_file)| {
                Self::build_par_df_entry(table_path, table_name.clone(), *is_file)
            })
            .collect();

        // Phase 2: acquire the write lock exactly once and extend. This is
        // the only place the lock is held during load_par_df, and its
        // duration is bounded by HashMap::insert, not filesystem I/O.
        let mut par_df = self.par_df.write();
        for (k, v) in new_entries {
            par_df.insert(k, v);
        }
        Ok(())
    }

    /// Recursively collect table entries under `dir`. `prefix` accumulates
    /// parent directory names to form dot-separated qualified table names.
    ///
    /// For each child of `dir`:
    /// - **File** → emitted as a single-file table with the qualified name.
    /// - **Directory containing partition files** (files whose name starts
    ///   with a date or year and an underscore, e.g. `2024.01.01_data` or `2025_01`) → emitted as a
    ///   partitioned table entry for `build_par_df_entry`.
    /// - **Directory without partition files** → treated as a namespace;
    ///   its name is appended to `prefix` and we recurse.
    fn collect_table_entries(
        dir: &PathBuf,
        prefix: &[String],
        out: &mut Vec<(PathBuf, String, bool)>,
    ) -> SpicyResult<()> {
        let read_dir =
            fs::read_dir(dir).map_err(|e| SpicyError::EvalErr(format!("OS err: {}", e)))?;

        let children: Vec<(PathBuf, String, bool)> = read_dir
            .filter_map(|e| match e {
                Ok(entry) => {
                    let is_file = entry.metadata().ok().map(|m| m.is_file()).unwrap_or(false);
                    let name = entry.file_name().to_string_lossy().to_string();
                    Some((entry.path(), name, is_file))
                }
                Err(e) => {
                    eprintln!("OS err: {}", e);
                    None
                }
            })
            .collect();

        for (child_path, child_name, is_file) in children {
            if is_file {
                if child_name.starts_with(".chili-partition-") || child_name == "schema" {
                    continue;
                }
                // Single-file table.
                let qualified_name = Self::build_qualified_name(prefix, &child_name);
                out.push((child_path, qualified_name, true));
            } else if Self::dir_has_partition_files(&child_path) {
                // Directory with partition files → table entry.
                let qualified_name = Self::build_qualified_name(prefix, &child_name);
                out.push((child_path, qualified_name, false));
            } else {
                // Namespace directory → recurse deeper.
                let mut new_prefix = prefix.to_vec();
                new_prefix.push(child_name);
                Self::collect_table_entries(&child_path, &new_prefix, out)?;
            }
        }
        Ok(())
    }

    /// Build a dot-separated qualified table name from prefix segments and a
    /// leaf name. Returns just the leaf name when `prefix` is empty.
    fn build_qualified_name(prefix: &[String], name: &str) -> String {
        if prefix.is_empty() {
            name.to_owned()
        } else {
            let mut parts: Vec<&str> = prefix.iter().map(|s| s.as_str()).collect();
            parts.push(name);
            parts.join(".")
        }
    }

    // Determine partition type from the stem, never the length of a sidecar
    // or a concurrently staged file. Older tables also use two-digit suffixes.
    fn shard_key(name: &str) -> Option<(DFType, i32)> {
        let (stem, suffix) = name.split_once('_')?;
        if suffix.is_empty() {
            return None;
        }
        match stem.len() {
            4 if stem.bytes().all(|c| c.is_ascii_digit()) => {
                let year = stem.parse().ok()?;
                (1000..=3999)
                    .contains(&year)
                    .then_some((DFType::ByYear, year))
            }
            10 => match SpicyObj::parse_date(stem).ok()? {
                SpicyObj::Date(day) => Some((DFType::ByDate, day)),
                _ => None,
            },
            _ => None,
        }
    }

    fn dir_has_partition_files(dir: &Path) -> bool {
        fs::read_dir(dir).is_ok_and(|entries| {
            entries.flatten().any(|entry| {
                Self::shard_key(&entry.file_name().to_string_lossy()).is_some()
                    && entry.metadata().is_ok_and(|m| m.is_file())
            })
        })
    }

    /// Build a single `PartitionedDataFrame` entry for one top-level entry
    /// under the HDB root. Returns `Some((table_name, par_df))` on success,
    /// `None` when the entry should be skipped (empty directory, invalid
    /// filenames, etc.). Runs entirely outside any shared lock — safe to
    /// invoke from rayon workers.
    fn build_par_df_entry(
        table_path: &PathBuf,
        table_name: String,
        is_file: bool,
    ) -> Option<(String, PartitionedDataFrame)> {
        // Top-level file → single table.
        if is_file {
            info!("loading single dataframe '{}'...", table_name);
            return Some((
                table_name.clone(),
                PartitionedDataFrame {
                    name: table_name,
                    df_type: DFType::Single,
                    path: table_path.to_string_lossy().to_string(),
                    pars: vec![],
                    empty_schema: None,
                },
            ));
        }

        // Top-level directory → partitioned table.
        let dir = match fs::read_dir(table_path) {
            Ok(d) => d,
            Err(e) => {
                error!("failed to read table dir {:?}: {}", table_path, e);
                return None;
            }
        };
        let mut keys = dir.flatten().filter_map(|entry| {
            let key = Self::shard_key(&entry.file_name().to_string_lossy())?;
            entry.metadata().ok()?.is_file().then_some(key)
        });
        let (df_type, first) = keys.next()?;
        let mut par_vec = vec![first];
        for (kind, key) in keys {
            if kind != df_type {
                error!("mixed date and year shards in {:?}", table_path);
                return None;
            }
            par_vec.push(key);
        }
        par_vec.sort_unstable();
        par_vec.dedup();

        // Proposal J: read the schema sentinel parquet file once at load
        // time and cache it as an empty DataFrame. Queries that hit a
        // missing partition return `empty_schema.clone().lazy()` instead
        // of re-scanning the sentinel file on every miss.
        let empty_schema = {
            let mut schema_path = table_path.clone();
            schema_path.push("schema");
            match std::fs::File::open(&schema_path) {
                Ok(f) => match ParquetReader::new(f).finish() {
                    Ok(df) => Some(Arc::new(df)),
                    Err(e) => {
                        warn!(
                            "failed to pre-read schema sentinel for {}: {} — will fall back to per-miss scan",
                            table_name, e
                        );
                        None
                    }
                },
                Err(_) => None, // no schema file — leave as None; scans fall back
            }
        };

        Some((
            table_name.clone(),
            PartitionedDataFrame {
                name: table_name,
                df_type,
                path: table_path.to_string_lossy().to_string(),
                pars: par_vec,
                empty_schema,
            },
        ))
    }

    /// Stamp `col` with `tick[0] + i` per row (`u64`). Used by `lpt` when the
    /// last argument is a column name.
    fn stamp_seq_column(df: &DataFrame, col: &str, base: i64) -> SpicyResult<DataFrame> {
        if base < 0 {
            return Err(SpicyError::EvalErr(
                "lpt stamp requires a non-negative tick[0] base".to_owned(),
            ));
        }
        let n = df.height();
        let mut vals = Vec::with_capacity(n);
        for i in 0..n {
            let seq = (base as u64).checked_add(i as u64).ok_or_else(|| {
                SpicyError::EvalErr("lpt seq stamp overflow".to_owned())
            })?;
            vals.push(seq);
        }
        let series = Series::new(col.into(), vals);
        let mut out = df.clone();
        if out.get_column_names().iter().any(|c| c.as_str() == col) {
            let _ = out.drop_in_place(col);
        }
        out.with_column(series.into_column())
            .map_err(|e| SpicyError::EvalErr(e.to_string()))?;
        Ok(out)
    }

    /// Log-before-broadcast tickerplant update under one lock.
    ///
    /// Third argument:
    /// - **int** `tick_index` — write `data` as given, then `tick[tick_index; 1]`
    /// - **sym/str** `stamp_col` — stamp `stamp_col` with `tick[0; 0] + i` (`u64`)
    ///   per row, write/publish the stamped frame, then `tick[0; count data]`
    ///
    /// Fourth argument `handle`: log-file handle bound inside the lock.
    ///
    /// Returns the new counter at the tick slot used.
    pub fn lpt(
        &self,
        table: &SpicyObj,
        data: &SpicyObj,
        tick_index_or_col: &SpicyObj,
        handle: &SpicyObj,
    ) -> SpicyResult<SpicyObj> {
        let _gate = self.lpt_lock.lock();
        let h = handle.to_i64()?;
        let table_name = table.str()?;

        let stamp_col = if tick_index_or_col.is_integer() || tick_index_or_col.is_bool() {
            None
        } else if tick_index_or_col.is_sym() || tick_index_or_col.is_str() {
            Some(tick_index_or_col.str()?.to_owned())
        } else {
            return Err(SpicyError::MismatchedTypeErr(
                "int | sym".to_owned(),
                tick_index_or_col.get_type_name(),
            ));
        };

        let stamped;
        let (payload, tick_index, tick_inc) = if let Some(col) = stamp_col.as_deref() {
            let SpicyObj::DataFrame(df) = data else {
                return Err(SpicyError::MismatchedTypeErr(
                    "dataframe".to_owned(),
                    data.get_type_name(),
                ));
            };
            let base = self.get_tick_count(0)?;
            stamped = SpicyObj::DataFrame(Self::stamp_seq_column(df, col, base)?);
            let nrows = df.height() as i64;
            (&stamped, 0usize, nrows)
        } else {
            (data, tick_index_or_col.to_i64()? as usize, 1i64)
        };

        let msg = SpicyObj::MixedList(vec![
            SpicyObj::Symbol("upd".into()),
            table.clone(),
            payload.clone(),
        ]);
        self.sync(&h, &msg)?;
        self.publish(
            &SpicyObj::Symbol("upd".into()),
            table,
            table_name,
            payload,
        )?;
        self.tick(tick_index, tick_inc)
    }

    pub fn tick(&self, index: usize, inc: i64) -> SpicyResult<SpicyObj> {
        if index >= MAX_HANDLE_NUM {
            return Err(SpicyError::HandleOutOfRangeErr(
                index as i64,
                MAX_HANDLE_NUM,
            ));
        }
        let mut tick_count = self.tick_count.write();
        tick_count[index] += inc;
        Ok(SpicyObj::I64(tick_count[index]))
    }

    /// Set the tick counter at `index` to an absolute `value` (not an increment).
    pub fn set_tick_count(&self, index: usize, value: i64) -> SpicyResult<SpicyObj> {
        if index >= MAX_HANDLE_NUM {
            return Err(SpicyError::HandleOutOfRangeErr(
                index as i64,
                MAX_HANDLE_NUM,
            ));
        }
        let mut tick_count = self.tick_count.write();
        tick_count[index] = value;
        Ok(SpicyObj::I64(tick_count[index]))
    }

    pub fn get_tick_count(&self, index: usize) -> SpicyResult<i64> {
        if index >= MAX_HANDLE_NUM {
            return Err(SpicyError::HandleOutOfRangeErr(
                index as i64,
                MAX_HANDLE_NUM,
            ));
        }
        Ok(self.tick_count.read()[index])
    }

    pub fn get_table_names(&self, start_with: &str) -> SpicyResult<SpicyObj> {
        let vars = self.vars.read();
        let mut table_names = Vec::new();
        for (k, obj) in vars.iter() {
            if k.starts_with(start_with) && obj.is_df() {
                table_names.push(k.clone());
            }
        }
        Ok(SpicyObj::Series(Series::new(
            "table_names".into(),
            table_names,
        )))
    }

    /// Enable or disable deactivating scheduled jobs after a fire error.
    pub fn set_jobs_deactivate_on_error(&self, enabled: bool) {
        *self.jobs_deactivate_on_error.write() = enabled;
    }

    /// Return whether jobs are deactivated after a fire error.
    pub fn jobs_deactivate_on_error(&self) -> bool {
        *self.jobs_deactivate_on_error.read()
    }

    pub fn execute_jobs(&self) {
        let mut active_jobs: HashMap<i64, Job> = HashMap::new();
        {
            let jobs = self.job.read();
            for (id, job) in jobs.iter() {
                if job.is_active && job::get_local_now_ns() >= job.next_run_time {
                    active_jobs.insert(*id, job.clone());
                }
            }
        }

        if !active_jobs.is_empty() {
            let quarantine = self.jobs_deactivate_on_error();
            for (id, job) in active_jobs.iter_mut() {
                let src_path = if self.repl_lang == Language::Chili {
                    format!("job{}.chi", id)
                } else {
                    format!("job{}.pep", id)
                };
                // A panicking job must not take the scheduler thread (and with
                // it every other job) down.
                let call = SpicyObj::String(self.repl_lang.format_call(&job.fn_name, &[]));
                let obj = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.eval(&mut Stack::new(None, 0, 0, ""), &call, &src_path)
                })) {
                    Ok(res) => res,
                    Err(_) => Err(SpicyError::EvalErr("job panicked".to_owned())),
                };
                let errored = obj.is_err();
                if let Err(e) = obj {
                    error!(
                        "failed to execute job id '{}' , fn_name '{}', err - {}\n",
                        id, job.fn_name, e
                    );
                };
                if errored && quarantine {
                    warn!(
                        "quarantining job id '{}' fn_name '{}' after error (deactivate_on_error)",
                        id, job.fn_name
                    );
                    job.is_active = false;
                } else if job.next_run_time + job.interval < job.end_time {
                    job.next_run_time += job.interval;
                } else {
                    job.is_active = false;
                }
                job.last_run_time = Some(job::get_local_now_ns());
            }

            // Write back only what the run decided, onto the entry as it is
            // now: a job deactivated or cleared while it ran stays that way.
            let mut jobs = self.job.write();
            for (id, ran) in active_jobs {
                if let Some(job) = jobs.get_mut(&id) {
                    job.next_run_time = ran.next_run_time;
                    job.last_run_time = ran.last_run_time;
                    if !ran.is_active {
                        job.is_active = false;
                    }
                }
            }
        }
    }

    pub fn add_job(&self, job: Job) -> i64 {
        let mut jobs = self.job.write();
        let id = jobs.keys().max().copied().unwrap_or(0) + 1;
        jobs.insert(id, job);
        id
    }

    pub fn list_job(&self) -> SpicyResult<DataFrame> {
        let jobs = self.job.read();
        let mut id = vec![];
        let mut fn_name = vec![];
        let mut start_time = vec![];
        let mut end_time = vec![];
        let mut interval = vec![];
        let mut last_run_time = vec![];
        let mut next_run_time = vec![];
        let mut is_active = vec![];
        let mut description = vec![];
        for (i, job) in jobs.iter() {
            id.push(*i);
            fn_name.push(job.fn_name.clone());
            start_time.push(job.start_time);
            end_time.push(job.end_time);
            interval.push(job.interval);
            last_run_time.push(job.last_run_time);
            next_run_time.push(job.next_run_time);
            is_active.push(job.is_active);
            description.push(job.description.clone());
        }
        let df = DataFrame::new(
            jobs.len(),
            vec![
                Column::new("id".into(), id),
                Column::new("fn_name".into(), fn_name),
                Column::new("start_time".into(), start_time)
                    .cast(&DataType::Datetime(TimeUnit::Nanoseconds, None))
                    .unwrap(),
                Column::new("end_time".into(), end_time)
                    .cast(&DataType::Datetime(TimeUnit::Nanoseconds, None))
                    .unwrap(),
                Column::new("interval".into(), interval)
                    .cast(&DataType::Duration(TimeUnit::Nanoseconds))
                    .unwrap(),
                Column::new("last_run_time".into(), last_run_time)
                    .cast(&DataType::Datetime(TimeUnit::Nanoseconds, None))
                    .unwrap(),
                Column::new("next_run_time".into(), next_run_time)
                    .cast(&DataType::Datetime(TimeUnit::Nanoseconds, None))
                    .unwrap(),
                Column::new("is_active".into(), is_active),
                Column::new("description".into(), description),
            ],
        )
        .map_err(|e| SpicyError::EvalErr(e.to_string()))?;
        Ok(df)
    }

    pub fn set_job_status(&self, id: i64, is_active: bool) -> SpicyResult<i64> {
        let mut jobs = self.job.write();
        let job = jobs
            .get_mut(&id)
            .ok_or_else(|| SpicyError::Err(format!("job id {} not found", id)))?;
        job.is_active = is_active;
        Ok(id)
    }

    pub fn set_job_status_by_pattern(&self, pattern: &str, is_active: bool) -> SpicyResult<Series> {
        let mut jobs = self.job.write();
        let mut ids = vec![];
        for (id, job) in jobs.iter_mut() {
            if job.description.contains(pattern) {
                job.is_active = is_active;
                ids.push(*id);
            }
        }
        Ok(Series::from_vec("id".into(), ids))
    }

    pub fn clear_job(&self) -> SpicyResult<()> {
        let mut jobs = self.job.write();
        jobs.clear();
        Ok(())
    }

    pub fn validate_auth_token(&self, stream: &mut TcpStream, users: &[String]) -> AuthInfo {
        let mut default_auth = AuthInfo {
            username: String::from("anonymous"),
            is_authenticated: false,
            version: 0,
        };

        let mut buffer = [0; 1024];

        // Bound the handshake: a peer that connects and never speaks is dropped.
        let _ = stream.set_read_timeout(Some(Duration::from_secs(AUTH_TIMEOUT_SECS)));
        // `user:password` + version byte + NUL may arrive in more than one segment.
        let read = (|| {
            let mut n = 0;
            while n < buffer.len() {
                match stream.read(&mut buffer[n..])? {
                    0 => break,
                    m => n += m,
                }
                if buffer[n - 1] == 0 {
                    break;
                }
            }
            Ok::<usize, std::io::Error>(n)
        })();
        let _ = stream.set_read_timeout(None);

        match read {
            Ok(n) => {
                if n < 2 {
                    error!("auth token too short ({} bytes)", n);
                    return default_auth;
                }
                let credentials = String::from_utf8_lossy(&buffer[..n - 2]).trim().to_string();
                let version = buffer[n - 2];
                if version < 3 {
                    error!(
                        "{} with version {} is not supported",
                        stream
                            .peer_addr()
                            .map(|a| a.to_string())
                            .unwrap_or_else(|_| "<unknown>".into()),
                        version
                    );
                    default_auth.version = version;
                    return default_auth;
                } else {
                    info!(
                        "{} with version {} connected",
                        stream
                            .peer_addr()
                            .map(|a| a.to_string())
                            .unwrap_or_else(|_| "<unknown>".into()),
                        version
                    );
                }

                let parts: Vec<&str> = credentials.splitn(2, ':').collect();

                let (username, password) = if parts.len() == 1 {
                    (parts[0], "")
                } else {
                    (parts[0], parts[1])
                };

                info!("validating auth token for user '{}'", username);

                // When this process has CHILI_IPC_TOKEN set, every client must
                // present it as the password (clients send the same variable
                // by default). Unset or empty keeps username-only admission.
                let server_token = env::var("CHILI_IPC_TOKEN").unwrap_or_default();
                if !server_token.is_empty()
                    && !constant_time_eq(server_token.as_bytes(), password.as_bytes())
                {
                    error!("user '{}' presented a wrong ipc token", username);
                    default_auth.username = username.to_string();
                    default_auth.version = version;
                    return default_auth;
                }

                if users.is_empty() || users.contains(&username.to_string()) {
                    return AuthInfo {
                        username: username.to_string(),
                        is_authenticated: true,
                        version,
                    };
                }
                default_auth
            }
            Err(e) => {
                error!("error reading auth credentials: {}", e);
                let _ = stream.shutdown(std::net::Shutdown::Both);
                default_auth
            }
        }
    }

    pub fn stats(&self) -> SpicyResult<SpicyObj> {
        let mut status = IndexMap::new();
        status.insert("lazy_mode".into(), SpicyObj::Boolean(self.is_lazy_mode()));
        status.insert(
            "repl_lang".into(),
            SpicyObj::String(self.repl_lang.as_str().to_owned()),
        );
        status.insert(
            "partitioned_df_count".into(),
            SpicyObj::I64(self.par_df.read().len() as i64),
        );
        status.insert(
            "parse_cache_len".into(),
            SpicyObj::I64(self.parse_cache.lock().len() as i64),
        );
        status.insert(
            "partitioned_df_paths".into(),
            SpicyObj::Series(Series::new(
                "path".into(),
                self.par_df
                    .read()
                    .values()
                    .map(|p| p.path.clone())
                    .collect::<Vec<String>>(),
            )),
        );

        let (handle_nums, queue_depths, total_queue_depth, queue_bytes, total_queue_bytes) = {
            let handles = self.handle.read();
            let mut nums = Vec::with_capacity(handles.len());
            let mut depths = Vec::with_capacity(handles.len());
            let mut bytes_v = Vec::with_capacity(handles.len());
            let mut total: i64 = 0;
            let mut total_bytes: i64 = 0;
            for (k, v) in handles.iter() {
                let (d, b) = v
                    .queued
                    .as_ref()
                    .map(|q| {
                        (
                            q.depth.load(std::sync::atomic::Ordering::Relaxed).max(0),
                            q.bytes.load(std::sync::atomic::Ordering::Relaxed).max(0),
                        )
                    })
                    .unwrap_or((0, 0));
                nums.push(*k);
                depths.push(d);
                bytes_v.push(b);
                total += d;
                total_bytes += b;
            }
            (nums, depths, total, bytes_v, total_bytes)
        };
        status.insert(
            "handle_count".into(),
            SpicyObj::I64(handle_nums.len() as i64),
        );
        status.insert(
            "handle_nums".into(),
            SpicyObj::Series(Series::new("handle".into(), handle_nums)),
        );
        status.insert(
            "queue_depth_by_handle".into(),
            SpicyObj::Series(Series::new("queue_depth".into(), queue_depths)),
        );
        status.insert("queue_depth_total".into(), SpicyObj::I64(total_queue_depth));
        status.insert(
            "queue_bytes_by_handle".into(),
            SpicyObj::Series(Series::new("queue_bytes".into(), queue_bytes)),
        );
        status.insert("queue_bytes_total".into(), SpicyObj::I64(total_queue_bytes));

        // `-1` when the current process cannot be read.
        let rss_bytes: i64 = match (sysinfo::get_current_pid(), sysinfo::System::new()) {
            (Ok(pid), Ok(mut sys)) => {
                sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
                sys.process(pid).map(|p| p.memory() as i64).unwrap_or(-1)
            }
            _ => -1,
        };
        status.insert("process_memory_rss_bytes".into(), SpicyObj::I64(rss_bytes));

        status.insert(
            "vars_len".into(),
            SpicyObj::I64(self.vars.read().len() as i64),
        );
        status.insert(
            "topic_count".into(),
            SpicyObj::I64(self.topic_map.read().len() as i64),
        );

        Ok(SpicyObj::Dict(status))
    }

    /// Bind a TCP listener on `port`. Sets `SO_REUSEADDR` before bind.
    pub fn bind_tcp_listener(port: i32, remote: bool) -> SpicyResult<TcpListener> {
        use socket2::{Domain, Protocol, Socket, Type};
        use std::net::SocketAddr;

        let ip = if remote { "0.0.0.0" } else { "127.0.0.1" };
        let addr: SocketAddr = format!("{}:{}", ip, port).parse().map_err(|e| {
            SpicyError::OsErr(format!("invalid listen addr {}:{} - {}", ip, port, e))
        })?;

        let socket = Socket::new(Domain::for_address(addr), Type::STREAM, Some(Protocol::TCP))
            .map_err(|e| {
                SpicyError::OsErr(format!("socket create failed on port {} - {}", port, e))
            })?;
        // SO_REUSEADDR: survive a peer's TIME_WAIT on restart.
        socket.set_reuse_address(true).map_err(|e| {
            SpicyError::OsErr(format!("set SO_REUSEADDR failed on port {} - {}", port, e))
        })?;
        socket
            .bind(&addr.into())
            .map_err(|e| SpicyError::OsErr(format!("bind failed on port {} - {}", port, e)))?;
        socket
            .listen(128)
            .map_err(|e| SpicyError::OsErr(format!("listen failed on port {} - {}", port, e)))?;

        info!("listening at port {}", port);
        Ok(socket.into())
    }

    /// Bind and run the accept loop; exits the process if bind fails.
    pub fn start_tcp_listener(self: &Arc<Self>, port: i32, remote: bool, users: Vec<String>) {
        let listener = match Self::bind_tcp_listener(port, remote) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("{} - {}", e, port);
                std::process::exit(1)
            }
        };
        if let Err(e) = self.install_tcp_listener(listener, users) {
            eprintln!("{} - {}", e, port);
            std::process::exit(1)
        }
    }

    pub fn install_tcp_listener(
        self: &Arc<Self>,
        listener: TcpListener,
        users: Vec<String>,
    ) -> SpicyResult<()> {
        self.start_listener(listener, users, None)
    }

    fn start_listener(
        self: &Arc<Self>,
        listener: TcpListener,
        users: Vec<String>,
        done: Option<std::sync::mpsc::Sender<()>>,
    ) -> SpicyResult<()> {
        listener
            .set_nonblocking(true)
            .map_err(|e| SpicyError::OsErr(e.to_string()))?;
        let mut slot = self.tcp_listener.lock();
        drop(slot.take());
        let weak = Arc::downgrade(self);
        *slot = Some(
            Worker::spawn("chili-listener", move |signal| {
                Self::accept_connections(weak, listener, users, signal);
                drop(done);
            })
            .map_err(|e| SpicyError::OsErr(format!("start listener: {e}")))?,
        );
        Ok(())
    }

    /// Blocking variant for callers which already own a listener thread.
    pub fn run_accept_loop(self: &Arc<Self>, listener: TcpListener, users: Vec<String>) {
        let (tx, rx) = std::sync::mpsc::channel();
        if let Err(e) = self.start_listener(listener, users, Some(tx)) {
            error!("could not start listener: {e}");
            return;
        }
        let _ = rx.recv();
    }

    fn accept_connections(
        state: Weak<Self>,
        listener: TcpListener,
        users: Vec<String>,
        signal: Arc<StopSignal>,
    ) {
        let users = Arc::new(users);
        while !*signal.stopped.lock() {
            let stream = match listener.accept() {
                Ok((s, _)) => s,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    if e.kind() != std::io::ErrorKind::WouldBlock {
                        warn!("accept failed, skipping: {e}");
                    }
                    if signal.wait(Duration::from_millis(20)) {
                        break;
                    }
                    continue;
                }
            };
            if let Err(e) = stream.set_nonblocking(false) {
                info!("set_nonblocking(false) failed, dropping connection: {}", e);
                let _ = stream.shutdown(std::net::Shutdown::Both);
                continue;
            }
            // Authenticate on the connection's own thread: a client that
            // connects and sends nothing must not stall the accept loop.
            let Some(state_tcp) = state.upgrade() else {
                break;
            };
            let users = Arc::clone(&users);
            let signal = signal.clone();
            thread::spawn(move || state_tcp.serve_connection(stream, &users, &signal));
        }
    }

    /// Handshake, register and serve one accepted connection. Runs on the
    /// connection's own thread for its whole life.
    fn serve_connection(
        self: &Arc<Self>,
        mut stream: TcpStream,
        users: &[String],
        signal: &StopSignal,
    ) {
        let state_tcp = Arc::clone(self);
        let auth_info = state_tcp.validate_auth_token(&mut stream, users);
        if !auth_info.is_authenticated {
            info!(
                "{}@{} failed to authenticate, disconnecting...",
                auth_info.username,
                stream
                    .peer_addr()
                    .map(|a| a.to_string())
                    .unwrap_or_else(|_| "<unknown>".into())
            );
            let _ = stream.shutdown(std::net::Shutdown::Both);
            return;
        }
        info!(
            "{}@{} connected",
            auth_info.username,
            stream
                .peer_addr()
                .map(|a| a.to_string())
                .unwrap_or_else(|_| "<unknown>".into())
        );
        let version_byte = if auth_info.version <= 6 { 6u8 } else { 9u8 };
        if let Err(e) = stream.write_all(&[version_byte]) {
            info!("version-byte write failed, dropping connection: {}", e);
            let _ = stream.shutdown(std::net::Shutdown::Both);
            return;
        }
        // if not set, small package will be pending for 40ms
        if let Err(e) = stream.set_nodelay(true) {
            // Non-fatal — connection still usable, just slower.
            info!("set_nodelay failed (continuing): {}", e);
        }
        let peer_addr = match stream.peer_addr() {
            Ok(a) => a.to_string(),
            Err(e) => {
                info!("peer_addr failed, dropping connection: {}", e);
                let _ = stream.shutdown(std::net::Shutdown::Both);
                return;
            }
        };
        let ipc_type = match IpcType::from_u8(auth_info.version) {
            Some(t) => t,
            None => {
                info!(
                    "unsupported ipc version {}, dropping connection from {}",
                    auth_info.version, peer_addr
                );
                let _ = stream.shutdown(std::net::Shutdown::Both);
                return;
            }
        };
        let cloned_stream = match stream.try_clone() {
            Ok(s) => s,
            Err(e) => {
                info!("stream try_clone failed, dropping connection: {}", e);
                let _ = stream.shutdown(std::net::Shutdown::Both);
                return;
            }
        };
        // Always keep a dup for force-close on shutdown / stop.
        let shutdown_dup = stream.try_clone().ok();
        // A handshake accepted by a retired listener must not install a
        // connection after shutdown has already disconnected all handles.
        let stopped = signal.stopped.lock();
        if *stopped {
            return;
        }
        let registration = match state_tcp.register_handle(
            Some(Box::new(cloned_stream)),
            &peer_addr,
            &format!("{}://{}", ipc_type, peer_addr,),
            false,
            ipc_type,
            ConnType::Incoming,
            0,
            0,
            shutdown_dup,
            None,
        ) {
            Ok(h) => h,
            Err(e) => {
                info!("set_handle failed, dropping connection: {}", e);
                let _ = stream.shutdown(std::net::Shutdown::Both);
                return;
            }
        };
        drop(stopped);
        if auth_info.version <= 6 {
            let mut stream = Box::new(stream);
            utils::handle_registered_q_conn(
                &mut stream,
                peer_addr.starts_with("127.0.0.1"),
                registration,
                state_tcp,
                &auth_info.username,
                None,
            )
        } else {
            utils::handle_registered_chili_conn(
                &mut stream,
                peer_addr.starts_with("127.0.0.1"),
                registration,
                state_tcp,
                &auth_info.username,
                None,
            )
        }
    }

    /// Spawn a background thread that polls the job scheduler at the
    /// configured `interval` (in milliseconds). Does nothing if
    /// `interval` is 0.
    pub fn start_job_scheduler(self: &Arc<Self>) {
        if self.interval == 0 {
            return;
        }
        let mut slot = self.scheduler.lock();
        if slot.is_some() {
            return;
        }
        let state = Arc::downgrade(self);
        let interval = Duration::from_millis(self.interval);
        *slot = Worker::spawn("chili-scheduler", move |signal| {
            while !*signal.stopped.lock() {
                let Some(engine) = state.upgrade() else { break };
                engine.execute_jobs();
                drop(engine);
                if signal.wait(interval) {
                    break;
                }
            }
        })
        .map_err(|err| error!("could not start scheduler worker: {err}"))
        .ok();
    }

    /// Spawn a background thread that monitors process memory usage
    /// against the configured `memory_limit` (in MB). Does nothing if
    /// `memory_limit` is 0.0.
    ///
    /// The monitor checks every 3 seconds. If memory exceeds the limit
    /// for two consecutive checks, the process exits.
    pub fn start_memory_monitor(&self) {
        if self.memory_limit <= 0.0 {
            return;
        }
        let memory_limit = self.memory_limit;
        let pid = sysinfo::get_current_pid().expect("Failed to get current pid");
        let mut slot = self.memory_monitor.lock();
        if slot.is_some() {
            return;
        }
        *slot = Worker::spawn("chili-memory", move |signal| {
            let mut sys = match sysinfo::System::new() {
                Ok(sys) => sys,
                Err(err) => {
                    warn!("Cannot initialize memory monitor: {}", err);
                    return;
                }
            };
            let mut is_over_limit = false;
            loop {
                sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
                if let Some(proc) = sys.process(pid) {
                    let memory_usage_mb = proc.memory() as f64 / 1_048_576.0;
                    if memory_usage_mb > memory_limit {
                        if is_over_limit {
                            if *signal.stopped.lock() {
                                return;
                            }
                            eprintln!(
                                "memory usage {:>6.2} MB exceeded limit {:>6.2} MB, exiting",
                                memory_usage_mb, memory_limit
                            );
                            process::exit(1);
                        } else {
                            warn!(
                                "memory usage {:>6.2} MB exceeded limit {:>6.2} MB, will exit if next check still exceeds",
                                memory_usage_mb, memory_limit
                            );
                            is_over_limit = true;
                        }
                    } else {
                        if memory_usage_mb > memory_limit * 0.9 {
                            warn!(
                                "memory usage {:>6.2} MB approaching 90%% of limit {:>6.2} MB",
                                memory_usage_mb, memory_limit
                            );
                        }
                        is_over_limit = false;
                    }
                } else {
                    warn!("Process {:?} not found, stopping memory limit check", pid);
                    break;
                }
                if signal.wait(Duration::from_secs(3)) {
                    break;
                }
            }
        }).map_err(|err| error!("could not start memory worker: {err}")).ok();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IpcType {
    // compatible with kdb+
    Q = 0,
    Chili = 1,
}

impl IpcType {
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            3 => Some(IpcType::Q),
            6 => Some(IpcType::Q),
            9 => Some(IpcType::Chili),
            _ => None,
        }
    }
}

impl Display for IpcType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IpcType::Q => write!(f, "q"),
            IpcType::Chili => write!(f, "chili"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnType {
    Incoming = 0,
    Outgoing = 1,
    Publishing = 2,
    Subscribing = 3,
    Disconnected = 4,
    File = 5,
    Sequence = 6,
    New = 7,
}

fn unix_millis() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Seconds a new connection has to complete the auth handshake.
const AUTH_TIMEOUT_SECS: u64 = 5;

/// Length-revealing but content-constant-time comparison for the ipc token.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}
