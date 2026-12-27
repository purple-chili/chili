//! Handle lifecycle: errors must not lose handles, closing must disconnect the
//! peer, and a dead subscriber must leave the topic map.

use std::{
    io::{Read, Seek, SeekFrom, Write},
    net::TcpStream,
    sync::Arc,
    time::{Duration, Instant},
};

use chili_core::{ConnType, EngineState, Func, IpcType, SpicyObj, utils, utils::send_auth};
use polars::prelude::*;

fn start_server() -> (Arc<EngineState>, u16) {
    let engine = Arc::new(EngineState::initialize());
    engine.set_arc_self(Arc::clone(&engine)).unwrap();
    let listener = EngineState::bind_tcp_listener(0, false).expect("bind");
    let port = listener.local_addr().unwrap().port();
    let srv = Arc::clone(&engine);
    std::thread::spawn(move || srv.run_accept_loop(listener, vec![]));
    (engine, port)
}

fn connect(port: u16) -> TcpStream {
    connect_version(port, 9)
}

fn connect_version(port: u16, version: u8) -> TcpStream {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    assert_eq!(send_auth(&mut s, "", "", version).unwrap(), version);
    s
}

fn wait_for(mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !condition() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for connection state"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn incoming(engine: &Arc<EngineState>) -> i64 {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let df = engine.list_handle().unwrap();
        let nums = df.column("num").unwrap().i64().unwrap();
        let conn = df.column("conn_type").unwrap().str().unwrap();
        for i in 0..df.height() {
            if matches!(conn.get(i), Some("Incoming") | Some("Publishing")) {
                return nums.get(i).unwrap();
            }
        }
        assert!(Instant::now() < deadline, "no inbound handle");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn handle_nums(engine: &EngineState) -> Vec<i64> {
    let df = engine.list_handle().unwrap();
    df.column("num")
        .unwrap()
        .i64()
        .unwrap()
        .into_no_null_iter()
        .collect()
}

fn subscriber_count(engine: &EngineState) -> usize {
    let df = engine.list_topic_map().unwrap();
    let lists = df.column("subscribers").unwrap().list().unwrap();
    (0..lists.len())
        .map(|i| lists.get_as_series(i).map(|s| s.len()).unwrap_or(0))
        .sum()
}

fn frame(v: i64) -> SpicyObj {
    SpicyObj::DataFrame(DataFrame::new(1, vec![Series::new("v".into(), vec![v]).into_column()]).unwrap())
}

fn open_log(engine: &EngineState, path: &std::path::Path) -> i64 {
    match engine
        .open_handle(&format!("file://{}", path.display()), 0)
        .unwrap()
    {
        SpicyObj::I64(h) => h,
        other => panic!("{other:?}"),
    }
}

#[test]
fn rejecting_an_open_keeps_the_next_q_and_chili_clients_connected() {
    for (version, scheme) in [(6, "q"), (9, "chili")] {
        let (server, port) = start_server();
        let reject = Func::new_side_effect_built_in_fn(
            Some(Box::new(|state, _, args| {
                if state.get_var("refused_handle").is_err() {
                    let h = args[1].to_i64()?;
                    state.close_handle(&h)?;
                    state.set_var("refused_handle", SpicyObj::I64(h))?;
                    wait_for(|| state.get_var("allow_hook_exit").is_ok());
                }
                Ok(SpicyObj::Null)
            })),
            2,
            "reject_first",
            &["user", "handle"],
        );
        let close_hook = Func::new_side_effect_built_in_fn(
            Some(Box::new(|state, _, args| {
                state.set_var("closed_handle", args[1].clone())?;
                Ok(SpicyObj::Null)
            })),
            2,
            "record_close",
            &["user", "handle"],
        );
        server
            .set_var("reject_first", SpicyObj::Fn(reject))
            .unwrap();
        server
            .set_var("record_close", SpicyObj::Fn(close_hook))
            .unwrap();
        server.set_on_conn_open_hook(Some("reject_first".into()));
        server.set_on_conn_close_hook(Some("record_close".into()));

        let mut refused = connect_version(port, version);
        assert_eq!(refused.read(&mut [0u8]).unwrap(), 0);
        wait_for(|| server.get_var("refused_handle").is_ok());
        let refused_handle = server.get_var("refused_handle").unwrap().to_i64().unwrap();
        let client = EngineState::initialize();
        let h = client
            .open_handle(&format!("{scheme}://127.0.0.1:{port}"), 0)
            .unwrap()
            .to_i64()
            .unwrap();
        let accepted_handle = incoming(&server);
        server.set_var("allow_hook_exit", SpicyObj::Null).unwrap();
        wait_for(|| server.get_var("closed_handle").is_ok());
        assert_eq!(
            server.get_var("closed_handle").unwrap().to_i64().unwrap(),
            refused_handle
        );
        assert_ne!(accepted_handle, refused_handle);
        assert_eq!(
            client
                .sync(&h, &SpicyObj::String("42;".into()))
                .unwrap()
                .to_i64()
                .unwrap(),
            42
        );
        server.shutdown();
    }
}

#[test]
fn handle_numbers_reuse_low_slots_through_churn() {
    let engine = EngineState::initialize();
    let register = || {
        engine.set_handle(
            None,
            "peer",
            "chili://peer",
            true,
            IpcType::Chili,
            ConnType::Incoming,
            0,
        )
    };
    let mut current = register().unwrap().to_i64().unwrap();
    for _ in 0..1100 {
        let next = register().unwrap().to_i64().unwrap();
        assert_eq!((current.min(next), current.max(next)), (4, 5));
        assert_eq!(engine.tick(next as usize, 1).unwrap().to_i64().unwrap(), 1);
        engine.disconnect_handle(&current).unwrap();
        current = next;
    }
    assert_eq!(handle_nums(&engine).len(), 2);
}

#[test]
fn handle_capacity_returns_an_error_and_recovers_after_close() {
    let engine = EngineState::initialize();
    let register = || {
        engine.set_handle(
            None,
            "peer",
            "chili://peer",
            true,
            IpcType::Chili,
            ConnType::Outgoing,
            0,
        )
    };
    for expected in 4..1024 {
        assert_eq!(register().unwrap().to_i64().unwrap(), expected);
    }
    assert!(register().is_err());
    engine.close_handle(&4).unwrap();
    assert_eq!(register().unwrap().to_i64().unwrap(), 4);
}

#[test]
fn disconnected_outgoing_handle_preserves_its_slot_for_reconnect() {
    let (server, port) = start_server();
    let client = EngineState::initialize();
    let h = client
        .open_handle(&format!("chili://127.0.0.1:{port}"), 0)
        .unwrap()
        .to_i64()
        .unwrap();
    client
        .set_callback(&h, "reconnect_callback".into())
        .unwrap();
    client.set_tick_count(h as usize, 12).unwrap();
    client.disconnect_handle(&h).unwrap();
    let dir = tempfile::tempdir().unwrap();
    assert_ne!(open_log(&client, &dir.path().join("log")), h);
    assert_eq!(client.open_handle("", h).unwrap().to_i64().unwrap(), h);
    assert_eq!(client.get_tick_count(h as usize).unwrap(), 12);
    assert_eq!(client.get_callback(&h).unwrap(), "reconnect_callback");
    assert_eq!(
        client
            .sync(&h, &SpicyObj::String("42;".into()))
            .unwrap()
            .to_i64()
            .unwrap(),
        42
    );
    server.shutdown();
}

#[test]
fn timed_out_eval_keeps_the_inbound_slot_reserved_until_it_returns() {
    let (server, port) = start_server();
    let pause = Func::new_side_effect_built_in_fn(
        Some(Box::new(|state, _, _| {
            state.set_var("eval_started", SpicyObj::Null)?;
            wait_for(|| state.get_var("allow_eval_exit").is_ok());
            Ok(SpicyObj::Null)
        })),
        1,
        "pause_eval",
        &["arg"],
    );
    server.set_var("pause_eval", SpicyObj::Fn(pause)).unwrap();
    server.set_eval_timeout_ms(100);
    let client = EngineState::initialize();
    let h = client
        .open_handle(&format!("chili://127.0.0.1:{port}"), 0)
        .unwrap()
        .to_i64()
        .unwrap();
    let paused_handle = incoming(&server);
    let err = client
        .sync(&h, &SpicyObj::String("pause_eval(1);".into()))
        .unwrap_err();
    assert!(err.to_string().contains("timed out"), "{err}");
    assert!(server.get_var("eval_started").is_ok());
    wait_for(|| {
        let df = server.list_handle().unwrap();
        df.column("conn_type").unwrap().str().unwrap().get(0) == Some("Disconnected")
    });
    let _replacement = connect(port);
    assert_ne!(incoming(&server), paused_handle);
    server.set_var("allow_eval_exit", SpicyObj::Null).unwrap();
    server.shutdown();
}

#[test]
fn open_handle_times_out_when_the_listener_never_answers() {
    // Bound but never accepted: the connect completes in the kernel backlog.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let client = EngineState::initialize();
    let started = Instant::now();
    let err = client
        .open_handle(&format!("chili://127.0.0.1:{port}"), 0)
        .unwrap_err()
        .to_string();
    assert!(err.contains("handshake timed out"), "{err}");
    assert!(started.elapsed() < Duration::from_secs(15));
    assert!(handle_nums(&client).is_empty());
}

#[test]
fn frames_read_after_a_local_close_are_not_evaluated() {
    let (server, port) = start_server();
    let close_self = Func::new_side_effect_built_in_fn(
        Some(Box::new(|state, _, args| {
            state.close_handle(&args[0].to_i64()?)?;
            state.set_var("closed", SpicyObj::Null)?;
            Ok(SpicyObj::Null)
        })),
        1,
        "close_self",
        &["handle"],
    );
    let mark = Func::new_side_effect_built_in_fn(
        Some(Box::new(|state, _, _| {
            state.set_var("marked", SpicyObj::Null)?;
            Ok(SpicyObj::Null)
        })),
        1,
        "mark",
        &["arg"],
    );
    server.set_var("close_self", SpicyObj::Fn(close_self)).unwrap();
    server.set_var("mark", SpicyObj::Fn(mark)).unwrap();

    let mut client = connect(port);
    let h = incoming(&server);
    let mut bytes = Vec::new();
    for msg in [
        SpicyObj::MixedList(vec![SpicyObj::Symbol("close_self".into()), SpicyObj::I64(h)]),
        SpicyObj::MixedList(vec![SpicyObj::Symbol("mark".into()), SpicyObj::I64(1)]),
    ] {
        let chunks = chili_core::serde9::serialize(&msg, false).unwrap();
        let len = chunks.iter().map(|c| c.len()).sum::<usize>() as u64;
        bytes.extend_from_slice(&[1, utils::MessageType::Async as u8, 0, 0, 0, 0, 0, 0]);
        bytes.extend_from_slice(&len.to_le_bytes());
        chunks.iter().for_each(|c| bytes.extend_from_slice(c));
    }
    client.write_all(&bytes).unwrap();

    wait_for(|| server.get_var("closed").is_ok());
    // Long enough for a reader that did not stop to evaluate the queued frame.
    std::thread::sleep(Duration::from_millis(200));
    assert!(server.get_var("marked").is_err());
    server.shutdown();
}

#[test]
fn closing_during_pre_eval_drops_the_body_for_both_ipc_protocols() {
    for (scheme, timeout_ms) in [("chili", 0), ("q", 0), ("chili", 10000), ("q", 10000)] {
        let (server, port) = start_server();
        server.set_eval_timeout_ms(timeout_ms);
        let pause = Func::new_side_effect_built_in_fn(
            Some(Box::new(|state, _, args| {
                state.set_var("paused_handle", args[1].clone())?;
                wait_for(|| state.get_var("resume_hook").is_ok());
                Ok(args[2].clone())
            })),
            3,
            "pause_hook",
            &["user", "handle", "query"],
        );
        let body = Func::new_side_effect_built_in_fn(
            Some(Box::new(|state, _, _| {
                state.set_var("body_ran", SpicyObj::Null)?;
                Ok(SpicyObj::Null)
            })),
            1,
            "record_body",
            &["arg"],
        );
        let close = Func::new_side_effect_built_in_fn(
            Some(Box::new(|state, _, _| {
                state.set_var("reader_done", SpicyObj::Null)?;
                Ok(SpicyObj::Null)
            })),
            2,
            "record_close",
            &["user", "handle"],
        );
        server.set_var("pause_hook", SpicyObj::Fn(pause)).unwrap();
        server.set_var("record_body", SpicyObj::Fn(body)).unwrap();
        server.set_var("record_close", SpicyObj::Fn(close)).unwrap();
        server.set_pre_eval_hook(Some("pause_hook".into()));
        server.set_on_conn_close_hook(Some("record_close".into()));

        let client = std::thread::spawn(move || {
            let engine = EngineState::initialize();
            let h = engine
                .open_handle(&format!("{scheme}://127.0.0.1:{port}"), 0)
                .unwrap()
                .to_i64()
                .unwrap();
            let query = SpicyObj::MixedList(vec![
                SpicyObj::Symbol("record_body".into()),
                SpicyObj::I64(1),
            ]);
            assert!(engine.sync(&h, &query).is_err());
        });
        wait_for(|| server.get_var("paused_handle").is_ok());
        let handle = server.get_var("paused_handle").unwrap().to_i64().unwrap();
        server.close_handle(&handle).unwrap();
        server.set_var("resume_hook", SpicyObj::Null).unwrap();
        wait_for(|| server.get_var("reader_done").is_ok());
        assert!(
            server.get_var("body_ran").is_err(),
            "{scheme}, timeout={timeout_ms}"
        );
        client.join().unwrap();
        server.shutdown();
    }
}

#[test]
fn release_reports_frames_discarded_before_and_during_disconnect() {
    for close_during_release in [false, true] {
        let (publisher, port) = start_server();
        let subscriber = Arc::new(EngineState::initialize());
        subscriber.set_arc_self(Arc::clone(&subscriber)).unwrap();
        let record = Func::new_side_effect_built_in_fn(
            Some(Box::new(|state, _, args| {
                state.set_var("last_applied", args[0].clone())?;
                Ok(SpicyObj::Null)
            })),
            1,
            "record_held_frame",
            &["frame"],
        );
        let hook = Func::new_side_effect_built_in_fn(
            Some(Box::new(|state, _, args| {
                let frame = args[2].list()?[1].to_i64()?;
                state.set_var("last_hook_frame", SpicyObj::I64(frame))?;
                if frame == 2 {
                    state.disconnect_handle(&args[1].to_i64()?)?;
                }
                Ok(args[2].clone())
            })),
            3,
            "before_held_frame",
            &["user", "handle", "query"],
        );
        subscriber
            .set_var("record_held_frame", SpicyObj::Fn(record))
            .unwrap();
        subscriber
            .set_var("before_held_frame", SpicyObj::Fn(hook))
            .unwrap();
        subscriber.set_pre_eval_hook(Some("before_held_frame".into()));
        let handle = subscriber
            .open_handle(&format!("chili://127.0.0.1:{port}"), 0)
            .unwrap()
            .to_i64()
            .unwrap();
        let peer = incoming(&publisher);
        subscriber.handle_publisher_ex(&handle, true).unwrap();
        for value in 1..=5 {
            let query = SpicyObj::MixedList(vec![
                SpicyObj::Symbol("record_held_frame".into()),
                SpicyObj::I64(value),
            ]);
            publisher.reply(&peer, &query).unwrap();
        }
        wait_for(|| subscriber.held_frame_count(handle) == 5);
        if !close_during_release {
            publisher.close_handle(&peer).unwrap();
            wait_for(|| {
                let handles = subscriber.list_handle().unwrap();
                handles.column("conn_type").unwrap().str().unwrap().get(0) == Some("Disconnected")
            });
        }
        let release = || subscriber.fn_call_exact(".handle.release", &[&SpicyObj::I64(handle)]);
        let error = release().unwrap_err().to_string();
        if close_during_release {
            assert!(error.ends_with("(processed 1, discarded 4)"), "{error}");
            assert_eq!(
                subscriber
                    .get_var("last_applied")
                    .unwrap()
                    .to_i64()
                    .unwrap(),
                1
            );
            assert_eq!(
                subscriber
                    .get_var("last_hook_frame")
                    .unwrap()
                    .to_i64()
                    .unwrap(),
                2
            );
        } else {
            assert!(error.ends_with("(processed 0, discarded 5)"), "{error}");
            assert!(subscriber.get_var("last_applied").is_err());
            assert!(subscriber.get_var("last_hook_frame").is_err());
        }
        assert_eq!(subscriber.held_frame_count(handle), 0);
        assert_eq!(release().unwrap().to_i64().unwrap(), 0);
        subscriber.shutdown();
        publisher.shutdown();
    }
}

#[test]
fn subscribing_on_a_non_outgoing_handle_keeps_the_handle() {
    let engine = Arc::new(EngineState::initialize());
    engine.set_arc_self(Arc::clone(&engine)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let log = open_log(&engine, &dir.path().join("tplog"));

    assert!(engine.handle_publisher(&log).is_err());
    assert!(engine.handle_publisher_ex(&log, true).is_err());
    assert!(
        handle_nums(&engine).contains(&log),
        "a rejected .handle.subscribing must not delete the log handle"
    );
    engine
        .lpt(
            &SpicyObj::Symbol("trade".into()),
            &frame(1),
            &SpicyObj::I64(0),
            &SpicyObj::I64(log),
        )
        .expect("the log handle still writes");
}

#[test]
fn close_handle_disconnects_the_peer() {
    let (engine, port) = start_server();
    let mut client = connect(port);
    let h = incoming(&engine);
    engine.close_handle(&h).unwrap();
    let mut buf = [0u8; 8];
    match client.read(&mut buf) {
        Ok(0) => {}
        Ok(n) => panic!("expected close, got {n} bytes"),
        Err(e) => assert!(
            !matches!(
                e.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
            ),
            "closing a handle must disconnect its peer: {e}"
        ),
    }
}

#[test]
fn a_departed_subscriber_leaves_the_topic_map() {
    let (engine, port) = start_server();
    let client = connect(port);
    let h = incoming(&engine);
    engine.handle_subscriber(&h).unwrap();
    engine.add_subscriber("trade", h).unwrap();
    engine.add_subscriber("quote", h).unwrap();
    assert_eq!(subscriber_count(&engine), 2);

    drop(client);
    let deadline = Instant::now() + Duration::from_secs(5);
    while subscriber_count(&engine) != 0 {
        assert!(
            Instant::now() < deadline,
            "subscriptions of a disconnected handle must be purged"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_log_cannot_be_opened_twice() {
    let engine = EngineState::initialize();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tplog");
    let h = open_log(&engine, &path);
    let err = engine
        .open_handle(&format!("file://{}", path.display()), 0)
        .unwrap_err()
        .to_string();
    assert!(err.contains("already open"), "{err}");
    // After closing it can be opened again.
    engine.close_handle(&h).unwrap();
    open_log(&engine, &path);
}

#[test]
fn reopened_log_handle_counter_is_absolute() {
    let engine = EngineState::initialize();
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a");
    let h = open_log(&engine, &a);
    for v in 0..3 {
        engine
            .lpt(
                &SpicyObj::Symbol("t".into()),
                &frame(v),
                &SpicyObj::I64(h as i64),
                &SpicyObj::I64(h),
            )
            .unwrap();
    }
    engine.close_handle(&h).unwrap();
    // Same number is reused for a fresh, empty log: its count must be 0, not 3.
    let h2 = open_log(&engine, &dir.path().join("b"));
    assert_eq!(h2, h, "test relies on handle number reuse");
    assert_eq!(engine.get_tick_count(h2 as usize).unwrap(), 0);
}

#[test]
fn undecodable_complete_frame_is_not_treated_as_a_torn_tail() {
    let engine = EngineState::initialize();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tplog");
    let h = open_log(&engine, &path);
    for v in 0..3 {
        engine
            .lpt(
                &SpicyObj::Symbol("t".into()),
                &frame(v),
                &SpicyObj::I64(0),
                &SpicyObj::I64(h),
            )
            .unwrap();
    }
    engine.close_handle(&h).unwrap();

    // Corrupt the type code of the second frame's payload; lengths stay intact.
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let total = file.metadata().unwrap().len();
    let mut len = [0u8; 8];
    file.seek(SeekFrom::Start(8)).unwrap();
    file.read_exact(&mut len).unwrap();
    let first = u64::from_le_bytes(len);
    let second_payload = 8 + 16 + first + 16;
    file.seek(SeekFrom::Start(second_payload)).unwrap();
    file.write_all(&[0x7f]).unwrap();
    file.sync_all().unwrap();

    // The walker starts after the 8-byte magic header, as `validateSeq` calls it.
    file.seek(SeekFrom::Start(8)).unwrap();
    let (count, valid_size) = utils::count_seq_messages(&mut file, true).unwrap();
    assert_eq!(count, 3, "frames after the bad one are still valid");
    assert_eq!(valid_size, total, "nothing after the bad frame may be truncated");
}

#[test]
fn pending_subscription_on_a_dead_handle_is_refused() {
    let (engine, port) = start_server();
    let client = connect(port);
    let h = incoming(&engine);
    drop(client);
    // wait for teardown to mark the handle
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let df = engine.list_handle().unwrap();
        let conn = df.column("conn_type").unwrap().str().unwrap();
        if (0..df.height()).any(|i| conn.get(i) == Some("Disconnected")) {
            break;
        }
        assert!(Instant::now() < deadline, "handle never disconnected");
        std::thread::sleep(Duration::from_millis(20));
    }
    // What a timed-out request's worker thread would do after its connection is gone.
    assert!(engine.subscribe_pending(&["trade"], h, None).is_err());
    assert!(engine.subscribe_pending(&["trade"], 9999, None).is_err());
    assert_eq!(subscriber_count(&engine), 0, "nothing may be left registered");
}

#[test]
fn a_log_held_by_another_engine_cannot_be_opened() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tplog");
    let first = EngineState::initialize();
    let h = open_log(&first, &path);
    first
        .lpt(
            &SpicyObj::Symbol("t".into()),
            &frame(1),
            &SpicyObj::I64(0),
            &SpicyObj::I64(h),
        )
        .unwrap();

    let second = EngineState::initialize();
    let err = second
        .open_handle(&format!("file://{}", path.display()), 0)
        .unwrap_err()
        .to_string();
    assert!(err.contains("another process"), "{err}");

    // Released with the handle.
    first.close_handle(&h).unwrap();
    open_log(&second, &path);
}

#[test]
fn shutdown_releases_workers_and_self_reference() {
    let mut state = EngineState::initialize();
    state.set_interval(60_000);
    state.set_memory_limit(100_000.0);
    let state = Arc::new(state);
    let weak = Arc::downgrade(&state);
    state.set_arc_self(state.clone()).unwrap();
    state.start_job_scheduler();
    state.start_memory_monitor();
    let listener = EngineState::bind_tcp_listener(0, false).unwrap();
    let port = listener.local_addr().unwrap().port();
    state.install_tcp_listener(listener, vec![]).unwrap();
    state.shutdown();
    state.shutdown();
    let _rebound = EngineState::bind_tcp_listener(port.into(), false).unwrap();
    drop(state);
    assert!(weak.upgrade().is_none());
}
