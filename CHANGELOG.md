# Changelog

All notable changes to this project will be documented in this file.

## [0.12.1] - 2026-12-27

### Fixed

- Tickerplants lock logs before repair and seed the counter from the locked
  handle. When only a gzip archive remains, startup restores a writable plain
  log and preserves the archive. Partial subscriptions initialize and replay
  only their requested topics.
- Partition writers stage complete Parquet shards, coordinate publication
  across writers, resolve relative paths at write time and treat brackets
  literally. Existing partition columns must have the right type and contain
  only the requested key, including in every ordered batch.
- Mounts recognize date and year shard names during staging and include
  historical dates. Partition pruning intersects all equality, membership
  and range predicates. Oversized limits and out-of-range nanosecond timestamps
  and durations raise errors.
- Shutdown stops pending jobs, the memory monitor, compaction and the listener.
  Stopped ports can be rebound immediately. Transient queries no longer grow
  the persistent source registry after cache eviction.
- The Python wheel installs `polars>=1.39.3,<2`. Native lazy results defer
  execution without exchanging version-specific query plans. `query_plan`
  consistently uses Pepper syntax. Writer return values are documented in bytes.
- Headless CLI startup requires a listener or scheduler and reports IPC
  readiness only after binding. Both wheel release workflows honor manual
  dry runs and build every platform from the same resolved revision.

## [0.12.0] - 2026-12-13

### Fixed

- `rparquet` reads an explicit local file's metadata and rows from one mapping
  during atomic replacement. Partition rechunking uses the same approach for
  each input shard.

### Validation

- The Parquet fixes in 0.11.13 were validated on macOS ARM64 and Linux ARM64
  with no panics, decoding errors, or incorrect results across 32,100 queries
  during 29,250 atomic shard replacements. Five Linux queries raised
  `ChiliEvalError` when a mounted partition temporarily had no visible shards.

## [0.11.13] - 2026-12-08

### Fixed

- Mounted Parquet queries read each selected shard's metadata and rows from
  the same mapping, even if a writer atomically replaces the shard mid-query.
  A mounted partition with no visible shards raises an error for equality,
  list, and range queries.
- Python `eval` and `fn_call` report unwinding Rust evaluation panics as
  `ChiliEvalError`, a subclass of `ChiliError`.

## [0.11.12] - 2026-11-29

### Fixed

- `.handle.release` raises an error with the processed and discarded frame
  counts when a disconnect prevents it from applying buffered messages. The
  error message has the stable suffix `(processed N, discarded M)`, where
  `N` and `M` are decimal frame counts.

### Clarified

- IPC admits pre-eval hooks and query bodies separately. A pre-eval hook may
  deny the request by raising an error. Once admitted, a hook or body can
  finish after close. A body still needs a live connection after its hook.

## [0.11.11] - 2026-11-29

### Fixed

- q and Chili IPC check connection ownership in the eval thread and again
  after the pre-eval hook. Closing or shedding a connection drops query bodies
  that have yet to pass this check. Bodies that have passed it can finish.

### Added

- `wparcBatches` and Python's `write_partitioned_df_batches` write ordered
  batches into a date or year partition with exact Parquet row-group lengths.
  Python accepts an iterable and consumes it incrementally.

## [0.11.10] - 2026-11-29

### Fixed

- An inbound connection's reader no longer evaluates messages it reads after
  the connection was closed with `.handle.close` or shed. A message whose
  evaluation already started still runs to completion.
- `.handle.open` on `q://` and `chili://` waits at most 5 seconds to connect
  and 5 seconds for the handshake reply, then fails with `handshake timed out`.
  It previously blocked forever when the listener could not accept, for
  example when it was out of file descriptors.
- Python `ChiliEngine.sync` and `async_` are safe to call from several threads.
  They no longer pass the handle through a shared `pyHandle` variable.
- A failed `accept` on the listener is logged as a warning.

## [0.11.9] - 2026-11-28

### Fixed

- Closing a connection in the q or Chili open hook no longer lets its reader
  disconnect a subsequent client. The handle number stays reserved through
  reader cleanup and any outstanding IPC evaluation.
- New handles reuse the lowest available number from 4 through 1023. Finished
  inbound connections can be recycled, while disconnected outgoing handles
  retain their number for reconnect. Opening a handle reports an error when all
  slots are in use.

## [0.11.8] - 2026-11-21

### Fixed

- Sync replacement partition shards before renaming them into place. On Unix,
  sync the table directory before and after removing old shards. Sync the
  initial schema sidecar before publishing it.

## [0.11.7] - 2026-11-19

### Fixed

- `.os.mem` refreshes system RAM and the current process's RSS, avoiding the
  system-wide process and GPU refresh that slowed calls on macOS in 0.11.6.

## [0.11.6] - 2026-11-18

### Fixed

- Build the Python extension's mimalloc with dynamic TLS so late imports on
  Linux do not require glibc's spare static TLS block. This addresses the
  import-order-dependent failure reported on Linux ARM64. macOS retains the
  system allocator; the CLI's allocator configuration is unchanged.
- Audit Linux wheel TLS relocations before release and test late imports under
  synthetic TLS pressure. Validation against mdata's original ARM64 suite is
  still required.


### Dependencies

- Upgrade Chumsky to 0.14.1, Reedline to 0.53.0, LRU to 0.19.0,
  parking_lot to 0.13.0, and sysinfo to 0.40.3.
- Refresh both Cargo lockfiles, including PyO3 0.29.3, Tokio, rustls,
  serde_json, and compression libraries. Retain Polars 0.55.2 and the
  workspace's patched polars-core revision.
- Adapt to sysinfo's fallible system initialization and Reedline's completion,
  Ctrl-C, and external-printer APIs, preserving nonblocking REPL logging.

## [0.11.5] - 2026-11-16

### Fixed

- The macOS Python extension uses Rust's system allocator instead of mimalloc
  v3, addressing the allocator-recursion path reported during engine
  construction under mixed parallel workloads. Other platforms and the CLI
  retain mimalloc. Confirmation against the affected macOS suite is pending.
- Log-aware broker subscriptions return the log path as a symbol, preserving
  Python `str` in the four-field tickerplant handshake. 0.11.4 returned `bytes`.
  Message replay bounds and the 0.11.4 sync-error behavior are unchanged.

## [0.11.4] - 2026-11-14

### Fixed

- File sync propagates the first non-interruption failure on the original
  descriptor, preserving the sequence log's advisory lock. Removed automatic
  reopen-and-retry, which could hide failed writeback and sync another file.
- Bundled subscribers replay to an exclusive message bound independent of
  stamped row counters. New `subscribeLog`/`subscribeFilteredLog` broker APIs
  capture the log path and message count with registration. The tickerplant
  reply preserves its first three fields and adds the message end as field 4.
  Upgrade both peers; new subscribers reject ambiguous legacy replies. Rebuild
  already affected subscriber state from retained logs.


### Documentation

- Clarify that frequent table-replacing retention trims can prevent background
  compaction from completing, and that empty-batch `upsertn` retention can copy
  retained numeric data under the variable write lock.
- Explain how input chunk layout affects streaming Parquet row groups and file
  bytes, including when automatic compaction changes the layout between snapshots.

## [0.11.3] - 2026-10-24

### Added

- `compact[table_symbol; target_rows]` merges small chunks on the calling thread
  outside the variable write lock, preserving existing large chunks. Publication
  retains concurrent `vstack` appends and is cancelled if another operation
  replaces, drains, trims, or otherwise mutates the table. The dataframe-value
  form returns a compacted copy. This does not implement retention.
- Automatic compaction for symbol-form `vstack` buffers is enabled by default,
  with 250 ms between passes and a 65,536-row grouping target. A separate Rust
  worker starts on the first nonempty append, processes changed tables, and
  stops on engine shutdown. Configure it with `.compact.configure[interval_ms;
  target_rows]` or Python `set_auto_compaction`; zero interval disables future
  passes. Python constructor options are `compaction_interval` and
  `compaction_target_rows`. The job scheduler is not required.

### Changed

- `wparquet` uses Polars' ordered streaming Parquet sink, matching the writer
  path used by Python Polars. Compression levels and the returned byte count
  remain supported. Row-group layout and file sizes can change; matching writer
  paths does not guarantee parity across different Polars versions.
- The Python extension now uses mimalloc for Rust allocations, matching the
  CLI and reducing allocation overhead in Parquet writing. Python's allocator
  is unchanged.

## [0.11.2] - 2026-10-23

### Added

- `vstack[table_symbol; dataframe]` atomically appends chunks to a named table,
  preserving historical buffers held by concurrent snapshots. It returns the
  incoming row count and applies the table's dtype/timezone coercion rules.
  Dataframe-value calls retain their existing behavior. Chunk growth and retention
  remain the caller's responsibility; this is an opt-in alternative to `upsert`
  for buffers that are queried or written concurrently.

### Fixed

- `wparquet` now passes its validated compression level to the zstd writer;
  previously every accepted level silently used the default.

## [0.11.1] - 2026-09-20

### Changed

- `upsertn` now trims before appending when an incoming batch fills the limit or a stored table is already oversized, skipping rows that cannot survive. Ordinary partial table updates retain in-place appending to avoid extra copying; dataframe-value calls trim a separate result first. Schema validation, incoming-row counts, atomic table updates, and unchanged dataframe inputs are preserved.

### Security

- Inbound IPC framing no longer trusts peer bytes. An unknown message type or a q length shorter than its header ends the connection with an error instead of panicking the connection thread; message bodies are read incrementally, so a header announcing an absurd length cannot make the process allocate (and abort on) memory the peer never sends; the uncompressed length of a compressed q message is sanity-checked before allocation; a panic while decoding a fully-read message becomes an error reply and the stream stays in sync
- Connection teardown runs from a drop guard, so a panic anywhere in a connection loop still marks the handle disconnected, releases its pending-subscribe buffer, and fires the close hook and `on_disconnected` callback. A panicking `on_disconnected` callback is logged and not retried
- Server-side `CHILI_IPC_TOKEN`: when the variable is set in the listening process, every client must present it as the password (clients already send the same variable by default). Previously the password was never checked. Unset keeps username-only admission
- The auth handshake runs on the connection's own thread with a 5 s read timeout and reads until the NUL terminator, so a client that connects and sends nothing no longer stalls the accept loop

### Fixed

- Replies and published frames could interleave on one socket. A connection thread wrote its Sync replies on its own dup of the socket while `publish` (or the subscriber's writer thread) wrote Async frames on another, with no common lock; the pending-subscribe handshake only covered a handle's first subscribe. A live subscriber that sent any later Sync request (a second `.tick.subscribeFiltered`, an unsubscribe, a query) could get a Response spliced into a published frame and lose framing for good. Every reply now goes through the handle's single serialized writer (`EngineState::write_reply`): the queued writer thread when there is one — which also keeps the order Response, buffered frames, live frames — else the handle's `rw` mutex
- q IPC compression corrupted every message of 1 MiB or more sent to a non-local peer: `serde6::compress` expects a complete message including the 8-byte header, callers passed the bare body and then prepended a second header with the compression flag clear. New `serde6::q_message` builds the header first, compresses the whole message and is written verbatim (sync, async and response paths)
- q serialization of a multi-chunk series copied the whole series length out of every chunk (heap over-read and a corrupt message); series are rechunked first and every copy is sized from the buffer it reads
- q serialization of nested numeric lists sized the value buffer by the number of lists, so `[[1,2],[3,4,5]]` panicked; nested bool lists wrote an uninitialised byte for `false`
- `wpar` / `wparc` with rechunk discarded the merge result and then deleted every existing shard, so a failed merge destroyed the partition. The merge now writes a per-partition temp file, its error is returned with the shards untouched, and on success the temp file is renamed over `_0000` before the other shards are removed (same rename-first order as overwrite)
- `.sub.recover` replayed the whole tick log on top of the rows a subscriber already held after every reconnect (it started from `tick[0; 0]`, which a subscriber never advances), and it re-subscribed from process-wide variables, so with one filtered and one unfiltered connection each handle recovered with whichever subscription was set up last — one topic lost, the other delivered twice. Subscription state is now kept per handle. A handle that receives every table unfiltered resumes from its own message count and, when the tickerplant moved to a new log meanwhile, finishes the old log first; any other handle sees only part of the log, so its own tables are reset and replayed from the start of the current log
- `.handle.subscribing` / `.handle.holding` on a handle that is not an outgoing connection (a tick log, an inbound client, an already-subscribing handle) returned an error but had already removed the handle from the map; validation now happens before removal
- `.handle.close` only dropped the map entry, so the peer stayed connected and an orphaned connection or reader thread kept running; it now shuts the socket down. A connection thread tears down its handle only while the number still belongs to the connection it served (`Handle::conn_id`), so a reused handle number is never disconnected by a stale thread
- Subscriptions of a disconnected, closed or shed handle are purged from the topic map (they were kept forever, `publish` kept filtering and serializing for them, and a reused handle number could inherit them); `shutdown` clears the topic map with the handles
- `.broker.subscribe` / `subscribeFiltered`: a failed promotion rolls the pending entry back, and a subscription made for a handle other than the calling connection goes live at once instead of buffering frames that nothing would ever flush
- Tick log: a frame length larger than the rest of the file is a torn tail (strict: an error), and payloads are read incrementally — a corrupt length could make `validateSeq`, `replay` or a log open allocate terabytes and abort. `validateSeq` with deserialize no longer ends the walk at a complete but undecodable frame, which made callers truncate every valid frame after it. Opening a `file://` log that is already open is an error (two writers keep independent offsets and the second open truncates), and a log handle's message counter is set absolutely, so a reused handle number does not inherit the previous file's count
- Jobs: `.job.addAfter` fired at the next poll instead of after its delay; `.job.add` accepted a zero interval, which fired on every poll forever; a job deactivated or cleared while it ran was re-activated by the write-back of its pre-run snapshot; a panicking job killed the scheduler thread; job ids come from the highest id, not the count
- Operators, wrong results: atom `xbar` returned its input unchanged (`5 xbar 17` was 17) and rounded floats where the series form floors; `and` of two same-type temporals returned the later one; `++` of two mixed lists dropped the right operand; a scalar divided by a matrix computed the matrix divided by the scalar; `timestamp | date` and `timestamp & date` tagged a nanosecond value as a millisecond datetime; atom `div` / `mod` truncated toward zero while the series forms floor (`-7 div 2` is now -4 and `-7 mod 3` is 2 in both); `2 pow -1` was 0 (now 0.5, and an overflowing integer power becomes a float); `sum` / `prod` of a dict returned its first value; single-key `aj` excluded exact-time matches that the multi-key form included
- Operators, panics from ordinary expressions: integer `div` / `mod` by zero (now null, as the series forms), `div` between series of different numeric dtypes, `mod` with a float on the left and a series or null on the right, `n ? 0` / `n ? 0.0` / `n ? ()` and negative float or temporal bounds for `?`, a function as an arithmetic operand, `take` from an empty table (an endless loop) or empty list, negative `shift` on a mixed list, `all` / `any` over a list or dict containing a null, atom `xbar` with a zero bar
- Evaluator: a Chili `else { ... }` block failed to load (`else if` and no-`else` worked); indexing a table at exactly its height panicked instead of returning a null row; `delete from t where c1, c2` deleted rows matching ANY clause (now rows matching ALL clauses, and a null predicate keeps the row); `update expr from t where ...` without an alias nulled every row the clause did not select; `h[]` on a handle and `eval[()]` panicked; indexing a dict, list or table with a column expression inside a query panicked instead of returning an error
- `chili -m` is documented in GB but was applied as MB (`-m 8` became a 1 GB limit)
- Python: a negative `Duration` reached Python with the wrong sign (-1 s arrived as +1 s)
- Parser: parse time was exponential in nesting depth — every level of `((..))` or `f(g(h(..)))` re-parsed its operand once per grammar alternative (9 nested parentheses in Pepper did not finish in 40 s; a 40-byte IPC message could pin a connection thread). Both grammars are left-factored: an operand is parsed once, then what follows decides between assignment, binary and (Pepper) application; a callable takes zero or more argument lists; a Chili statement body is parsed once with an optional `;`. 40 levels now parse in milliseconds. As a side effect a function literal or `$[..]` can be called or used as the left side of an operator (`function(x){x+1}(3)`, `$[c;1;2]+1`)
- Lexer: scientific notation with a signed exponent (`1e-5` was an error, `1.5e+3` evaluated to 4.5) and float vectors that start with integers (`1 2.5` lexed as `1 2`, `.`, `5`)
- `||`, `&&` and `??` raised "Name '||' is not defined": evaluation was implemented but the AST conversion never built the node. The right side is evaluated only when needed
- Decoders: nesting is limited to 128 levels (the recursion could overflow the stack, which cannot be caught, from a few kilobytes of `[[[[..` sent by a peer or found in a corrupt log frame) and list / dict capacity is no longer reserved from a count on the wire
- Timezone conversion (`utc`, `local`, `tz`) panicked on a wall-clock time that happened twice or never happened across a daylight-saving change, taking the whole query with it. An ambiguous time is the earlier one; a skipped time is shifted over the gap
- `trim` / `trims` / `trime` stripped nothing inside a query, `pad` padded on the opposite side inside a query, and `replace` replaced only the first match for a series or inside a query while the atom form replaced all
- `.tick.rollLog` reset `tick[0]` in two statements outside `lpt_lock`: a `.tick.upd` in between left the replay bound one frame short for the rest of that log, and rolling to the log already open reset the counter to a stale value. New `.handle.rotateTick[handle; uri; tick_index]` rotates and sets the counter in one locked section, and a no-op roll changes nothing. `.tick.createLog` sets `tick[0]` instead of adding to it
- `chili` REPL: more than 20 log records during a script import or a long evaluation blocked every logging thread forever (the log sink is a small channel drained only while reading a line); it no longer blocks and falls back to stderr
- String literal escapes were validated by the lexer but never decoded: `"a\nb"` was four characters and `"\\"` two backslashes. `\\ \/ \" \b \f \n \r \t` are now decoded
- `0n 0n 0n` is a null vector of length 3 (it was a single null, so `count 0n 0n 0n` was 1 and a table column of nulls failed)
- A list of datetime atoms unified to microseconds while datetimes are milliseconds everywhere else, so `(2024.01.01T00:00:00; ...)` read as dates in 1970
- q decoder: a char atom decoded as its byte value in text (`"a"` became `"97"`); symbols that are not valid UTF-8 (Latin-1 data) or not NUL-terminated, a dict with char values, a table with a month or enum column now return an error or decode instead of panicking; null temporal atoms (`0Np`, `0Nz`, `0Nd`, `0Nm`, `0Nn`) decode to null (`0Np` was a date in 1707, `0Nz` was 2000-01-01, `0Nm` panicked); a month atom decoded to a day number 1.4 million days off (the epoch was added where every other conversion subtracts it)
- Subscriber queue grace window: the clock was only reset by an enqueue that found the queue under its bounds, so with a byte bound a healthy subscriber could be shed at once by one large frame long after an earlier episode had drained. An enqueue that finds the queue empty starts a fresh episode
- Python: `shutdown()` in a forked child is a no-op (it could deadlock on a lock held at fork time and it shut down sockets shared with the parent, cutting the parent's connections); `add_at_time` uses the UTC offset in force at the target time, not now, so a job scheduled across a daylight-saving change no longer fires an hour off
- A sequence log is locked exclusively (advisory) while it is open, so a second process cannot open — and truncate — a log another process is still writing. Plain text files are not locked
- A `.broker.subscribe` evaluated after its connection was gone (a timed-out request still running on its worker thread) could register a subscription that nothing would ever activate or remove; registration now checks the handle under the same guard the disconnect purge takes
- The q Sync error reply for an undecodable message is now a framed Response (8-byte header + body); it was written without a header and desynchronised the client
- `serde9::deserialize` on an empty buffer returns an error instead of indexing out of bounds
- `open_handle` no longer unwraps `set_nodelay` / `shutdown` results

## [0.11.0] - 2026-09-19

### Added

- Chained calls now apply successive argument groups left to right: Pepper supports `f[1;2][3]`, and Chili supports `f(...)(...)` with its existing arity rules. This also supports calling returned functions and chaining collection lookups.
- Series support single-argument call indexing (`v[1]`, `v 1`, and Chili's `v(1)`) using the same rules as `v @ index`, including integer-vector and negative indices. Multiple arguments are rejected.
- Python bindings now map `polars.Expr` to and from Chili expressions, including expressions inside lists and dictionaries. Functional queries accept explicit Polars columns, filters, and aggregations; plain strings remain literal values.
- `upsertn[table; data; n]` — append dataframe or list data and retain at most the last `n` rows in append order. A table symbol updates global state atomically and returns the incoming row count; a dataframe value returns a new dataframe without changing the original. Zero retains an empty dataframe with the same schema; negative limits are rejected. Creating a table requires dataframe data.

### Fixed

- `//` line comments now terminate at end of input as well as at a newline, so trailing comments in eval strings and source files no longer get interpreted as operators and names when the final newline is absent.
- Pepper now treats `(x)` as grouping when used as a call target, fixing parenthesized dictionary lookups such as `(d)["key"]` and calls such as `(f[1;2])[3]`. Explicit list targets `(x;)`, `(x;y)`, and `()` retain their list behavior.
- Partially applying an existing projection now preserves its bound arguments and fills only its remaining argument positions. Repeated application such as `f[1][2][3]` no longer loses earlier values.
- Series indexing with an integer vector now returns null for an index equal to the series length instead of panicking; this applies to both `@` and series call syntax.
- Namespaced globals adjacent to query operators now retain their leading dot (`date=.t.d`, `date>=.t.start`). The operator lexer fix also resolves these lookups in partition predicates.
- Binary fill (`^`) now supports scalar operands: a null right operand is replaced by the left value, and a non-null right operand is preserved. Unsupported operand combinations now report a binary `^` error with both types instead of a misleading unary `fill` error.
- Indexed assignment now resolves function-local dictionaries and dictionary parameters before globals. A same-named global no longer replaces the local dictionary's contents; ordinary assignments inside functions remain local, while explicitly dotted names update globals.
- Compact subtraction such as `5-1`, `n-1`, and `f[]-1` now treats a minus immediately following a value as subtraction. Whitespace-separated negative arguments and vectors (`f -1`, `1 -1`) retain their behavior.
- Operator-token repetition now consumes only identical characters, so negative operands can follow operators without spaces (`n*-1`, `n+-1`, and `n>=-1`). Repeated operators such as `++` remain intact, and mixed comparison operators `!=`, `<=`, and `>=` are recognized explicitly.
- Failed source imports can now be retried without editing the file. Import completion is tracked separately from source registration, so parse and runtime errors no longer cause subsequent imports to be silently skipped. Successfully imported unchanged source is still skipped, circular imports still terminate, and concurrent attempts to import the same source report an import-in-progress error.
- `try`/`catch` now returns the last value of the executed branch instead of always returning null. Empty branches still return null, and explicit function returns and catch errors continue to propagate.
- Recasting an existing symbol to `sym` or `cat` now preserves its value instead of adding a display backtick, including symbols inside mixed lists. Mixed lists retain their shape; use a Polars categorical Series from Python for a typed symbol series.
- Casting a scalar symbol to `str` now returns its underlying value without the display backtick, matching symbol-series casts. Symbol display formatting is unchanged.
- Python `fn_call` now raises `TypeMismatchError` when too few or too many arguments are supplied, instead of returning projection text. Pepper expressions still support partial application, and named projections can be called from Python with their remaining arguments.
- `upsert[df; data]` now includes incoming dataframe rows in its returned dataframe. Previously, it extended a temporary clone and discarded it. The original dataframe remains unchanged.

## [0.10.10] - 2026-09-15

### Added

- Subscriber-side hold buffer — `.handle.holding[h]` starts the reader for an outgoing handle with live frames parked in this process; `.handle.release[h]` applies them in arrival order and goes live (returns the count). Stock `.sub.init` / `.sub.initFiltered` / `.sub.recover` now hold before `replay` and release after it, so the backlog of a slow replay (cold boot of a chained tickerplant) sits in the subscriber, not in the tickerplant's outbound queue
- Subscriber queue bounds as policy on an unbounded queue: `set_subscriber_queue_max_bytes` (serialized bytes; `0` = none) alongside the frame bound, and `set_subscriber_queue_grace_ms` — a queue must stay over a bound for that long before its subscriber is shed (`0` = at the first breach, as before)
- `stats()` reports `queue_bytes_by_handle` / `queue_bytes_total` next to the frame depths (kdb+ `.z.W` equivalent)

### Changed

- Publishing subscribers default to a queued writer thread with **no bound** (`subscriber_queue_max = 0`), so `publish` / `lpt` never block on a slow consumer; memory grows with the backlog and is visible in `stats()`. The blocking direct write on the publishing thread, which held `lpt_lock` across a stalled socket, is now opt-in with `subscriber_queue_max < 0`. If a handle's writer is still shared at subscribe time the handle stays on the direct path with a warning instead of failing the subscribe
- Published frames are serialized into one contiguous buffer per distinct filter (one heap allocation per queued frame instead of one per serialized chunk)
- Disconnecting or shedding a queued subscriber drops its queue sender, so the writer thread exits and releases the socket it owns
- Outgoing TCP handles keep a shutdown dup, carried onto the Subscribing entry, so `shutdown` / disconnect actually closes a subscriber's socket and its reader thread exits; previously a subscriber engine's shutdown left the reader thread, its socket, and the publisher's side of the connection alive

## [0.10.9] - 2026-09-15

### Changed

- `.broker.subscribe` / `.broker.subscribeFiltered` return the replay bound (`tick[0]`, read in the same `lpt_lock` section as the pending registration) instead of null. `.tick.subscribe` / `.tick.subscribeFiltered` hand that bound to the subscriber as `info[1]`; a separate `tick[0; 0]` read after registration is no longer the bound
- `.broker.subscribe` / `.broker.unsubscribe` accept any str/sym list for `topics` — str, sym, str/sym series, or a mixed list of str/sym (what `.tick.subscribe` passes)

### Fixed

- Subscribe handshake gap — a frame published between the replay bound and `activate_subscribers` reached neither the replay nor the live stream (0.10.8 regression from the handshake tear fix). `publish` / `lpt` now buffer frames for pending handles in publish order; `activate_subscribers` writes the buffer right after the sync Response, before the handle goes live, under the `topic_map` guard `publish` already holds across its writes. Every frame after the bound reaches the subscriber exactly once
- Pending-handshake buffer is released on failed / timed-out subscribe and on peer disconnect, and is bounded by `subscriber_queue_max` when set (overflow sheds the handle like a slow consumer)

## [0.10.8] - 2026-09-10

### Added

- `nowz[timezone]` — current wall-clock time labeled with `timezone`, for query comparisons against tz-aware columns (`time < nowz[`UTC]`). `now` remains a naive/`Timestamp`; `setz` is unchanged
- `lpt[table; data; tick_index_or_col; handle]` — fourth argument is the log handle bound inside `lpt_lock` (callers pass `.tick.msgHandle` or any other sequence handle). Stock `.tick.upd` is `lpt[table; data; 0; .tick.msgHandle]`

### Fixed

- Query-context comparisons against function operands (`now[]`, `sum`, `count`, …) return `UnsupportedQueryJTypeErr` instead of panicking via `as_expr().unwrap()`; over IPC the client now gets an error response instead of hanging on `sync()`
- Inbound IPC eval catches Rust panics (`catch_unwind`) and returns them as Sync error responses, so a panicking request cannot park the caller when `eval_timeout_ms` is 0
- Listener peer disconnect drops the accept-path writer Arc and shutdown-clone FDs (`disconnect_handle` / `shutdown_handle_io`); previously two CLOSED descriptors were stranded per departed peer
- Query call position prefers a **builtin** fn over a same-named column (`count sym` / `count[sym]` when the table has `count`); column remains via `'count'` or operand position. Non-builtin bindings do not override the column
- `tick` docstring documents cross-connection atomicity of increments
- Short duration literals `0DHH:MM` (e.g. `0D00:05`) parse as durations; previously failed tokenization and surfaced as `Invalid Handle`
- Subscribe handshake vs publish tear — `.broker.subscribe` / `subscribeFiltered` register **pending** until the sync Response is written, then `activate_subscribers`; `publish`/`lpt` skip non-live handles so Async frames cannot interleave into the schema reply
- `upsert`/`insert` extend in place with repair-on-error (truncate back to pre-extend height if Polars mid-column `extend` fails); DataFrame upserts coerce to target dtypes first; MixedList upserts cast to target dtypes; `drain` refuses to clear a non-rectangular frame

## [0.10.7] - 2026-09-03

### Fixed

- Tick-log rotation vs `lpt`/`sync` race — `rotate_handle` takes `lpt_lock`; `sync` keeps New→Sequence under the per-handle writer mutex (`HandleWriter`) and only mirrors `conn_type` when the writer `Arc` is still current (no stamp-back onto a fresh New entry). Concurrent sequence writers no longer insert a second magic header. Lock order stays `lpt_lock → handle → rw` (no re-entry of the handle map while holding `rw`).

## [0.10.6] - 2026-09-01

### Fixed

- Engine deadlock when `lpt`/`sync`, `fsync_handle`, `stats`, and TCP accept ran concurrently — `sync` no longer re-enters `handle.read()` while holding the per-handle I/O mutex; `fsync_handle`/`close_handle`/`rotate_handle` take a read guard only to clone the `rw` arc before flushing; `publish` drops `topic_map` before `handle.write()`

## [0.10.5] - 2026-08-23

### Added

- `setz[timezone; timestamp]` — attach a timezone label to a datetime/timestamp without converting physical values (for comparing naive `D`/`T` literals to tz-aware columns, e.g. `time > setz[`UTC; 2026.08.25D00:00:00]`)

### Fixed

- `delete qty, price from t` — bare column ids (and multi-column lists) work for column delete
- `xbar` on `Datetime` with a time zone (e.g. `Datetime('ns','UTC')`) — floor on the physical i64 and restore unit+tz; previously only `Datetime(_, None)` matched and tz-aware series failed casting `Duration` → datetime

## [0.10.4] - 2026-08-18

### Added

- `lpt[table; data; stamp_col]` — when the last argument is a symbol/string, stamp that column with `tick[0; 0] + i` (`u64`) per row under the same lock, log/publish the stamped frame, then `tick[0; count data]`. Integer last argument is unchanged (`tick[tick_index; 1]`, no stamp).

## [0.10.3] - 2026-08-14

### Added

- `lpt[table; data; tick_index]` — atomic tickerplant update: write `(`upd; table; data)` to `.tick.msgHandle`, `.broker.publish`, then `tick[tick_index; 1]`, under one lock. Stock `.tick.upd` calls `lpt[table; data; 0]`.
- `semi[keys; left; right]` / `anti[keys; left; right]` DataFrame joins (Polars semi/anti join wrappers; existed since 0.9.x but were undocumented)

### Fixed

- Concurrent sequence-log writes on one handle no longer corrupt the tplog — re-read `conn_type` under the per-handle mutex so a second writer cannot take the `New` path after the first frame and insert a spurious magic header

## [0.10.2] - 2026-08-14

### Fixed

- `prod` on Series no longer process-panics — enable Polars `product` feature in `chili-op`
- Python scalar `Date` → `datetime.date` uses calendar days from the CE epoch (`PyDate::new`) instead of `from_timestamp`, so west-of-UTC timezones no longer shift the calendar day

## [0.10.1] - 2026-08-07

### Changed

- Polars **0.55.1 → 0.55.2** (patched `polars-core` tag `v0.55.2`)
- Python bindings: **pyo3 0.29.1 → 0.29.2**

## [0.10.0] - 2026-08-05

### Changed

- Polars **0.54.4 → 0.55.1** (patched `polars-core` tag `v0.55.1`)
- Python bindings: **pyo3 0.29.1**, **pyo3-polars 0.28.0**
- `date` arithmetic with an integer **series** (`date +/- i64` series) now **errors** instead of broadcasting element-wise (Polars 0.55 no longer supports that path)
- CLI: reedline **0.48 → 0.49**

### Fixed

- Python `Date` → `datetime.date` conversion updated for pyo3 0.29 (`from_timestamp` day count via `f64`)

## [0.9.9] - 2026-07-29

### Added

- Linux aarch64 wheels (`manylinux_2_28_aarch64`, `musllinux_1_2_aarch64`) for `chili-sauce` and `chili-pie` release CI

## [0.9.8] - 2026-07-29

### Added

- `tock[index; value]` / `EngineState::set_tick_count` / Python `ChiliEngine.set_tick_count` — set a tick counter to an absolute value (for reseeding after `validateSeq` without the increment workaround)
- `unique` on DataFrames — stable row dedup keeping the first occurrence of each duplicate row

### Fixed

- expression-mode `fill` / `^` argument order — `fill[value; x]` now fills nulls in `x` with `value` (matching the non-expression path); previously the expression path swapped the operands
- `.sub.recover` now passes `tick[0; 0]` (message counter) into `replay` instead of projecting unary `tick[0]`, so backlog replay starts at the correct offset
- partition overwrite (`wpar` / `wparc`) always write-then-rename; temp shards use `{date}.tmp_0000` so they do not match the `{date}_*` partition glob (avoids empty-partition crash windows and accidental glob pickup of temps). The unused `atomic` arg was removed from `wparc` / `write_partitioned_df_custom` / `write_partition_native_full` (now 8 args: … overwrite, compression)

## [0.9.7] - 2026-07-22

### Added

- `set_on_bad_msg_hook` / `get_on_bad_msg_hook` / `clear_on_bad_msg_hook` on `EngineState` and Python `ChiliEngine` — pepper `name(index; error; bytes)` fired when a tplog frame fails deserialize or apply. Replay continues past corrupt frames; with a hook registered, eval-replay apply failures also continue instead of halting
- `.tick.createLog` discovers `<date>.gz` when the plain dated tplog path is missing (hk / log-rotation layout)

### Fixed

- `unify_series` only attempts atom-list unification when every element type code is in the atom range (`(-20, 0)`), so mixed lists containing non-atoms (e.g. functions at `-102`) are no longer mis-handled as uniform atom series

## [0.9.6] - 2026-07-16

### Added

- `stop_tcp_listener` on `EngineState` and Python `ChiliEngine` — stop the accept loop and release the listen port without tearing down the whole engine

### Fixed

- `shutdown()` now stops the TCP listener and force-closes all IPC connections; previously it only cleared the handle map, leaving the listen socket in `LISTEN` and still accepting/serving traffic (port stayed unusable for re-bind in-process)
- eval timeout now shuts down the inbound TCP connection when the handler exits; previously the socket stayed `ESTABLISHED` and the client's next `sync` on that handle blocked forever
- `.broker.validateSeq` / `.broker.validateSeqStrict` and `file://` handle open now accept whole-file gzip sequence logs (`.seq.gz` or gzip magic), so `init_tick` recovery works on compressed tplogs without gunzip-to-temp

## [0.9.5] - 2026-07-10

### Added

- `set_eval_timeout_ms` and `eval_timeout_ms` on `EngineState` and Python `ChiliEngine` — optional wall-clock limit for inbound IPC eval; on timeout the client gets an error and the connection closes (`0` disables)
- Integration test for IPC eval timeout (`eval_ipc_timeout_test.rs`)
- `set_on_conn_open_hook`, `set_on_conn_close_hook`, and matching `get_` / `clear_` on `EngineState` and Python `ChiliEngine` — engine-wide `(user; handle)` hooks when inbound IPC conn handlers start and exit (errors logged and ignored; distinct from per-handle `.handle.onDisconnected`)
- Integration test for conn lifecycle hooks (`conn_lifecycle_hook_test.rs`)
- `replay` / `replay_chili_msgs_log` accepts whole-file gzip (`.seq.gz` or gzip magic); skip uses read-and-discard so non-seekable streams work

## [0.9.4] - 2026-06-29

### Added

- `set_subscriber_queue_max` on `EngineState` and Python `ChiliEngine` — optionally shed Publishing subscribers whose outbound queue fills (`try_send` + dedicated writer thread); default `0` disables
- Post-eval audit hook — `set_post_eval_hook`, `get_post_eval_hook`, and `clear_post_eval_hook`; `eval_with_pre_hook` fires `(user; handle; query; result; error)` after inbound IPC evaluation (hook errors are logged and ignored)
- `set_post_eval_hook`, `clear_post_eval_hook`, and `get_post_eval_hook` on Python `ChiliEngine`
- `.handle.reply` built-in and `EngineState::reply` — fire-and-forget async write to any connected handle, including incoming caller connections
- `set_jobs_deactivate_on_error` and `jobs_deactivate_on_error` on `EngineState` and Python `ChiliEngine` — optionally deactivate scheduled jobs after a fire error instead of rescheduling every interval
- Pre-eval request hook — `EngineState::eval_with_pre_hook`, `set_pre_eval_hook`, and `get_pre_eval_hook`; inbound IPC requests can be routed through a registered `(user; handle; query) -> query'` function before evaluation (allow, rewrite, or deny via `raise`)
- `set_pre_eval_hook`, `clear_pre_eval_hook`, and `get_pre_eval_hook` on Python `ChiliEngine`
- `.broker.subscribeFiltered` built-in — register a subscriber on one topic with an optional per-handle row filter (`column` + allowed values); empty values means no filter
- `.tick.subscribeFiltered` and `.sub.initFiltered` pepper helpers — filtered live broadcast with unfiltered historical replay; filter state is restored on `.sub.recover`
- `filters` parameter on Python `ChiliEngine.subscribe()` — `{topic: (column, [values])}`; each filtered topic uses its own connection
- `bind_tcp_listener` and `run_accept_loop` on `EngineState` — separate synchronous bind from the blocking accept loop
- Integration tests for post-eval hook (`post_eval_hook_test.rs`), slow-subscriber shed (`slow_subscriber_shed_test.rs`), async reply (`async_reply_test.rs`), job quarantine (`job_quarantine_test.rs`), pre-eval hook (`pre_eval_hook_test.rs`), filtered subscribe (`test_tick_sub_filtered.py`), TCP listener bind behavior (`test_tcp_listener_bind.py`), partition atomic overwrite / codec (`partition_atomic_codec_test.rs`), and engine stats introspection (`engine_stats_introspection_test.rs`)
- `EngineState::stats()` — subscriber outbound queue depth (`queue_depth_by_handle`, `queue_depth_total`), process RSS (`process_memory_rss_bytes`), open handles (`handle_count`, `handle_nums`), and bound-var / topic counts (`vars_len`, `topic_count`)
- `wparc` built-in — customized partition write (`atomic` single-shard overwrite, per-call Parquet compression); `wpar` unchanged at 7 args
- `write_partition_native_full` exported from `chili-op`
- `write_partitioned_df_custom` on Python `ChiliEngine`

### Changed

- Publishing subscribers can use a bounded outbound queue: `publish` and `signal_eod` `try_send` whole frames and shed subscribers when the queue is full
- Handle I/O (`sync`, `async_`, `reply`, `publish`, `signal_eod`) runs blocking reads/writes under per-handle mutexes instead of holding the global handle map lock — slow connections no longer serialize all handle operations
- `execute_jobs` deactivates a failing scheduled job when `jobs_deactivate_on_error` is enabled; default behaviour (log and reschedule) is unchanged
- Inbound IPC conn handlers (`handle_q_conn`, `handle_chili_conn`) use `eval_with_pre_hook` instead of `eval` when a pre-eval hook is registered; local/REPL eval is unchanged
- `EngineState::publish` now accepts the update frame and applies per-subscriber row filters before serializing; each distinct filter is serialized once and shared across matching handles
- Python `start_tcp_listener` binds synchronously and raises `ChiliError` when the port is unavailable, instead of failing asynchronously via process exit
- TCP listener bind uses `socket2` with `SO_REUSEADDR` set before bind
- `SpicyObj::to_str_vec` accepts a `MixedList` of strings/symbols so Python symbol lists work as filter values
- DataFrame extend paths (`upsert`, `insert`, subscriber topic append) relabel incoming datetime timezone tags to match the target frame when time units match, so `extend` succeeds across naive vs tagged columns without shifting timestamps

## [0.9.3] - 2026-06-20

### Added

- `.broker.validateSeqStrict` built-in — strict variant of `validateSeq` that returns an error on any corrupt or truncated frame instead of silently truncating; opens the file read-only

### Fixed

- `serde9::deserialize` now returns `Err` instead of panicking on truncated/torn frames — buffer-derived-length slices are bounds-checked via a `take` helper, so `count_seq_messages` torn-tail recovery works as designed
- Fixed Boolean Series deserialization mismatch — `length` (bit count) was incorrectly used as a byte count to slice the bitmap data; now reads remaining bytes (`&data_bytes[i..]`) to match what `serialize_bitmap` actually writes

## [0.9.2] - 2026-06-14

### Fixed

- `SyncFile` now recovers from sticky EIO by closing and reopening the underlying fd on `flush()` failure, fixing the `fsync_handle` / `rotate_handle` wedge on transient I/O errors
- `replay_chili_msgs_log` now tolerates torn trailing records (partial headers, short payloads, corrupt frames) — stops at the last valid frame with a warning instead of crashing replay
- `close_handle` now logs flush errors instead of silently swallowing them

## [0.9.1] - 2026-06-11

### Added

- `drain(id)` built-in — atomically take the accumulated DataFrame for a subscriber topic variable and reset it to a 0-row frame with the same schema, all under a single write-lock; eliminates the O(rows-so-far) cost of polling `get_var` on high-throughput subscribers
- `drain` method on Python `ChiliEngine` — `engine.drain(topic)` returns a `polars.DataFrame`

## [0.9.0] - 2026-05-25

### Added

- `.handle.fsync` built-in — explicitly flush a file handle's buffered data to disk (`fdatasync`), giving users on-demand durability control
- `SyncFile` wrapper in `utils.rs` — makes `Write::flush` call `sync_data()` so that file handle flushes issue `fdatasync` instead of the default no-op
- `detect_conn_type` utility in `utils.rs` — shared file-type detection (New/File/Sequence) from magic header bytes, used by `prepare_file_writer` and `validate_seq`
- `count_seq_messages` utility in `utils.rs` — walks sequence file frames and returns `(msg_count, valid_byte_size)`, used by `prepare_file_writer` and `validate_seq`
- `fsync_handle` method on Python `ChiliEngine` — exposes `.handle.fsync` via `fn_call`
- `async_` and `execute` on `EngineState` — positive handle numbers use sync IPC/file writes; negative handle numbers send async IPC without waiting for a response
- String literals in `eval_op` / `eval_call` are parsed and evaluated as Chili/Pepper query source (inline `eval_str` behavior)
- `py.typed` marker in `chili-py` for PEP 561 type checkers

### Changed

- `rotate_handle` skips rotation when the target URI already exists in the handle map, avoiding duplicate file handles for the same path
- `rotate_handle` now accepts non-empty files and sets `tick_count` to the existing message count for sequence files
- `close_handle` now flushes the writer (best-effort `fdatasync`) before dropping the handle
- `rotate_handle` now flushes the old handle's writer before replacing it, ensuring all data is durable on disk before the new file is opened
- `prepare_file_writer` returns `(writer, conn_type, msg_count)` — for sequence files, truncates to the last valid message boundary and reports the message count
- `validate_seq` refactored to use `detect_conn_type` and `count_seq_messages` utilities
- Handle sends in eval route through `execute` instead of always calling `sync`
- TCP incoming listener logs and drops bad connections instead of panicking on accept, auth, or handle setup failures

### Fixed

- `sync` no longer deadlocks when marking a handle disconnected after a failed write (sets `ConnType::Disconnected` inline instead of re-acquiring the handle lock)

## [0.8.2] - 2026-05-24

### Added

- `rotate_handle(handle_num, uri)` built-in (`.handle.rotate`) — swap a file handle's writer to a new `file://` path and reset its tick counter, enabling log rotation without closing/reopening handles
- `query_plan(query, hdb_path)` in Python bindings — returns the Polars logical plan string for a query without executing it, useful for query-tuning workflows
- `add_at_time(fn_name, start_time, description)` in Python bindings — schedule a pepper function to fire once at a given time on the chili job scheduler thread
- `table_count()` in Python bindings — return the number of partitioned tables currently loaded
- `lazy` parameter on `ChiliEngine.eval()` — when `True`, DataFrame results are returned as `polars.LazyFrame`
- `write_partitioned_df` now accepts `datetime.date` directly for the `date` parameter
- Default arguments for `tick(index=0, inc=1)` and `get_tick_count(index=0)`
- `test-py` task in Taskfile for running pytest on chili-py
- Parse cache unit tests and log-rotation integration tests
- Criterion benchmark for categorical eval in `chili-op`
- Register `LOG_FN` in Python engine for logging support
- Package import support in `import` — paths starting with `@` or alphabetic characters are resolved as chiz package imports (e.g. `import "@scope/dep-name/util"` resolves to `$CHIZPATH/@scope/dep-name/<version>/src/util.chi`)
- Version is resolved from local `chiz_index.json` or global `$CHIZPATH/.index`; import fails if the package is not found in either index
- File extension order follows the current language setting (`.chi` first in Chili mode, `.pep` first in Pepper mode)
- Supports deeper module paths (e.g. `import "@scope/pkg/sub/module"` → `src/sub/module.chi`)

### Changed

- Moved `prepare_file_writer` helper to `utils.rs`, shared between `open_handle` and `rotate_handle`
- `LazyCell` → `LazyLock` for the regex style constant (thread-safe)
- GIL released around `load_par_df`, `clear_par_df`, `add_at_time`, and `query_plan` in Python bindings
- `eval()` in Rust binding simplified — lazy/eager normalization moved to the Python layer
- Replaced `disconnect_handle` with `ConnType::Disconnected` flag on send errors to avoid killing subscriber handles
- `signal_eod` refactored for robustness
- Moved `logger.rs` from `chili-bin` to `chili-op`

### Fixed

- `upsert` / `insert` clippy lint fixes (unnecessary references)

## [0.8.0] - 2026-05-03

### Added

- Python bindings package "chili-sauce" for the Chili engine via PyO3
- `load_par_df` now recursively traverses subdirectories to discover tables, producing dot-separated qualified names (e.g. `load("/path/sub")` loads `sub.trade`, `sub.order`)
- `HandleOutOfRangeErr` error variant for handle numbers outside 0..1024
- Tick/Sub publish-subscribe system for Python bindings:
  - `init_tick(schema, log_dir, date)` — initialize the tick engine with table schemas
  - `publish(table, data)` — publish data to subscribers
  - `subscribe(tick_socket, topics)` — subscribe to a tick engine and replay log
  - Bundled `tick.pep` and `sub.pep` scripts for tick and subscriber logic
- `list_handle()` — return a DataFrame listing all active handles (num, socket, conn_type, ipc_type, is_local, on_disconnected)
- `.handle.exists` built-in function to check if a handle exists
- `job_interval` and `memory_limit` parameters to `EngineState` constructor (Python and Rust)
- `start_job_scheduler()` and `start_memory_monitor()` methods on `EngineState`
- `src_path` parameter to `eval()` in the Python binding for source location in error traces
- `tick(index, inc)` and `get_tick_count(index)` now accept an index parameter for multiple tick counters

### Changed

- Moved `check_memory_usage`, job scheduler, and memory monitor logic from `chili-bin` into `chili-core::EngineState` methods
- `sysinfo` dependency moved from `chili-bin` to `chili-core`
- `upsert` now supports `MixedList` in addition to `Series` for the collection argument

### Fixed

- **serde9 nested mixed list deserialization** — fixed a critical bug where nested `MixedList` items were deserialized from a hardcoded buffer offset (byte 16) instead of the current position, causing inner list elements to be read as the parent list's data. This was the root cause of broker topic misregistration in IPC pub/sub.
- Added bounds guard on `tick_count` access — handle numbers outside 0..1024 now return an error instead of panicking

## [0.7.5] - 2026-04-15

### Added

- Criterion benchmarks for `chili-op` (`load_par_df`, `scan`, `eval`, `write_partition`)
- Integration tests covering HDB partition loading + selection (R1 regression guard)
- `write_partition_native` helper for writing partitions programmatically

### Changed

- `load_par_df` now builds table metadata in parallel and shrinks the write-lock window
- `write_partition` optimizes parquet output for partition pruning by tuning row group size when sorting

### Fixed

- Partition discovery is now deterministic (partition vectors are sorted before binary-search-based lookups)
- Partition predicate handling now scans all where-clauses and preserves non-partition filters (fixes missing rows for `where date=...` / ranges)

## [0.7.4] - 2026-03-21

### Added

- Cache source code from REPL and IPC connections for printing error messages

## [0.7.2] - 2026-02-24

### Removed

- Removed the `%` operator
- Vim syntax highlighting support, chiz will support it soon

### Fixed

- Fixed the handling of Windows paths
- Fixed the symbol token for Windows paths
- Fixed `upsert` and `insert` to support DataFrame as the first argument

## [0.7.1] - 2026-02-22

### Added

- Supported Windows

## [0.7.0] - 2026-02-21

### Added

- Refactored to use chumsky as the parser
- Unified the binaries into one chili binary
- Added `-P` or `--pepper` flag to enable REPL using pepper syntax
- Supported macOS

## [0.6.4] - 2026-02-08

### Added

- Improved the handling of MixedList in the deserialization process to return an empty list when appropriate.
- Modified ListExp, SelectExp, ByExp, Table, Matrix, and Dict to support optional trailing commas.
- Enhanced BracketExp and ColNames to maintain consistency with the new syntax rules.

## [0.6.3] - 2026-01-25

### Added

- Lazy evaluation mode for the runtime
- New built-in function `collect` to collect a lazy DataFrame
- `os.pid` to retrieve the process ID
- `os.version` to retrieve the operating system version
- `os.syntax` to retrieve the syntax type (chili or pepper)

## [0.6.2] - 2025-12-14

### Added

- New built-in function `insert` to insert data from DataFrame or list and keep the last record for each group
- New built-in function `.os.mem` to retrieve memory statistics
- Memory limit command line option for the runtime

### Changed

- Enhanced upsert function to enforce DataFrame type for the first argument
- Updated parser to support new syntax for column definitions

## [0.6.1] - 2025-12-10

### Added

- Support for new syntax highlighting and validation in Chili language
- Short-circuit evaluation for logical operators (`||`, `&&`, `??`) in AST and evaluation logic
- Support for `if` statements with optional `else` blocks for `chili` language
- New binary operators and control keywords in grammar definitions

### Changed

- Enhanced startup banner with vintage feature support and updated graphics
- Updated job function name formatting in EngineState evaluation
- Updated parser to support new control flow structures
- Adjusted tests to reflect changes in parsing and evaluation structure

### Fixed

- Corrected comparison operator in 'lt' function

## [0.6.0] - 2025-12-07

### Added

- Initial release of Chili
- Support for two language syntaxes:
  - chili: a modern programming language similar to JavaScript
  - pepper: a vintage programming language similar to q
- Integration with Polars for data manipulation
- Support for Arrow/Parquet data storage
- Vim syntax highlighting support
