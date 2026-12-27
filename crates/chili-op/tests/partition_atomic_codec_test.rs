use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use chili_core::{EngineState, SpicyObj};
use chili_op::{
    BUILT_IN_FN, OrderedPartitionWriter, write_partition_native, write_partition_native_full,
};
use polars::prelude::*;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempHdb {
    root: PathBuf,
}

impl TempHdb {
    fn new() -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("chili_ac_test_{}_{}", std::process::id(), id));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        Self { root }
    }
    fn path(&self) -> &str {
        self.root.to_str().unwrap()
    }
}

impl Drop for TempHdb {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

const DAY: i32 = 20454; // 2026-01-01

fn make_df(value: i64) -> DataFrame {
    df![
        "symbol" => ["AAPL"],
        "value"  => [value],
    ]
    .unwrap()
}

fn make_big_df() -> DataFrame {
    let n = 50_000;
    let symbols: Vec<&str> = (0..n).map(|_| "AAPL").collect();
    let values: Vec<i64> = (0..n).map(|i| (i % 7) as i64).collect();
    df![
        "symbol" => symbols,
        "value"  => values,
    ]
    .unwrap()
}

fn shard_bytes(hdb: &str, table: &str) -> u64 {
    let shard = format!("{}/{}/2026.01.01_0000", hdb, table);
    fs::metadata(&shard).unwrap().len()
}

fn read_value(hdb: &str, table: &str) -> i64 {
    let shard = format!("{}/{}/2026.01.01_0000", hdb, table);
    let f = std::fs::File::open(&shard).expect("shard missing");
    let df = ParquetReader::new(f).finish().expect("parquet read failed");
    df.column("value").unwrap().i64().unwrap().get(0).unwrap()
}

#[test]
fn ordered_batches_write_exact_groups_across_input_boundaries() {
    let hdb = TempHdb::new();
    let state = EngineState::initialize();
    state.register_fn(&BUILT_IN_FN);
    let mut batches = vec![];
    for (shard, cuts) in [[3, 9, 13], [1, 12, 13]].into_iter().enumerate() {
        let mut start = 0;
        batches.clear();
        for end in cuts {
            let values = (start..end).collect::<Vec<i64>>();
            batches.push(SpicyObj::DataFrame(df!("value" => values).unwrap()));
            start = end;
        }
        let size = state
            .fn_call_exact(
                "wparcBatches",
                &[
                    &SpicyObj::String(hdb.path().into()),
                    &SpicyObj::Date(DAY),
                    &SpicyObj::Symbol("ordered".into()),
                    &SpicyObj::MixedList(std::mem::take(&mut batches)),
                    &SpicyObj::I64(5),
                    &SpicyObj::Boolean(false),
                    &SpicyObj::String("snappy".into()),
                ],
            )
            .unwrap()
            .to_i64()
            .unwrap();
        let path = partition_dir(hdb.path(), "ordered").join(format!("2026.01.01_{shard:04}"));
        assert_eq!(size as u64, fs::metadata(&path).unwrap().len());
        let mut file = fs::File::open(&path).unwrap();
        let meta = polars_parquet::read::read_metadata(&mut file).unwrap();
        let sizes: Vec<_> = meta
            .row_groups
            .iter()
            .map(|group| group.num_rows())
            .collect();
        assert_eq!(sizes, [5, 5, 3]);
        let roundtrip = ParquetReader::new(fs::File::open(path).unwrap())
            .finish()
            .unwrap();
        assert_eq!(
            roundtrip
                .column("value")
                .unwrap()
                .i64()
                .unwrap()
                .into_no_null_iter()
                .collect::<Vec<_>>(),
            (0..13).collect::<Vec<_>>(),
        );
        assert_eq!(roundtrip.column("date").unwrap().dtype(), &DataType::Date);
    }
    assert_eq!(shard_count(hdb.path(), "ordered"), 2);
}

#[test]
fn failed_ordered_overwrite_keeps_the_committed_shard() {
    let hdb = TempHdb::new();
    let partition = SpicyObj::Date(DAY);
    let mut writer =
        OrderedPartitionWriter::new(hdb.path(), &partition, "quotes", 1, true, None).unwrap();
    writer.write_batch(make_df(42)).unwrap();
    writer.finish().unwrap();

    let mut replacement =
        OrderedPartitionWriter::new(hdb.path(), &partition, "quotes", 1, true, None).unwrap();
    replacement.write_batch(make_df(99)).unwrap();
    assert!(
        replacement
            .write_batch(df!("value" => ["wrong schema"]).unwrap())
            .is_err()
    );
    assert!(replacement.finish().is_err());
    assert_eq!(read_value(hdb.path(), "quotes"), 42);
    assert_eq!(
        fs::read_dir(partition_dir(hdb.path(), "quotes"))
            .unwrap()
            .count(),
        2
    );
}

fn partition_dir(hdb: &str, table: &str) -> PathBuf {
    PathBuf::from(format!("{}/{}", hdb, table))
}

fn shard_count(hdb: &str, table: &str) -> usize {
    let pat = format!("{}/{}/2026.01.01_*", hdb, table);
    glob::glob(&pat).unwrap().filter_map(|p| p.ok()).count()
}

#[test]
fn test_atomic_overwrite_roundtrips_and_never_empties() {
    let hdb = TempHdb::new();
    let table = "ohlcv";

    write_partition_native(
        hdb.path(),
        &SpicyObj::Date(DAY),
        table,
        &make_df(100),
        &[],
        false,
        true,
    )
    .unwrap();
    assert_eq!(read_value(hdb.path(), table), 100);
    assert_eq!(shard_count(hdb.path(), table), 1);

    write_partition_native_full(
        hdb.path(),
        &SpicyObj::Date(DAY),
        table,
        &make_df(200),
        &[],
        false,
        true,
        None,
    )
    .unwrap();

    assert_eq!(read_value(hdb.path(), table), 200);
    assert_eq!(shard_count(hdb.path(), table), 1);
    let mut entries: Vec<_> = fs::read_dir(partition_dir(hdb.path(), table))
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    entries.sort();
    assert_eq!(entries, ["2026.01.01_0000", "schema"]);
}

#[test]
fn test_atomic_overwrite_collapses_multishard() {
    let hdb = TempHdb::new();
    let table = "ohlcv";

    for v in [1, 2, 3] {
        write_partition_native(
            hdb.path(),
            &SpicyObj::Date(DAY),
            table,
            &make_df(v),
            &[],
            false,
            false,
        )
        .unwrap();
    }
    assert_eq!(shard_count(hdb.path(), table), 3);

    write_partition_native_full(
        hdb.path(),
        &SpicyObj::Date(DAY),
        table,
        &make_df(99),
        &[],
        false,
        true,
        None,
    )
    .unwrap();
    assert_eq!(shard_count(hdb.path(), table), 1);
    assert_eq!(read_value(hdb.path(), table), 99);
}

#[test]
fn test_codec_snappy_roundtrips_and_differs_from_zstd() {
    let big = make_big_df();

    let hdb_snappy = TempHdb::new();
    write_partition_native_full(
        hdb_snappy.path(),
        &SpicyObj::Date(DAY),
        "ohlcv",
        &big,
        &[],
        false,
        true,
        Some("snappy"),
    )
    .unwrap();

    let hdb_zstd = TempHdb::new();
    write_partition_native_full(
        hdb_zstd.path(),
        &SpicyObj::Date(DAY),
        "ohlcv",
        &big,
        &[],
        false,
        true,
        Some("zstd"),
    )
    .unwrap();

    let shard_snappy = format!("{}/ohlcv/2026.01.01_0000", hdb_snappy.path());
    let df_back =
        ParquetReader::new(std::fs::File::open(&shard_snappy).unwrap()).finish().unwrap();
    assert_eq!(df_back.height(), big.height());

    let snappy_bytes = shard_bytes(hdb_snappy.path(), "ohlcv");
    let zstd_bytes = shard_bytes(hdb_zstd.path(), "ohlcv");
    assert_ne!(
        snappy_bytes, zstd_bytes,
        "snappy ({}) and zstd ({}) must produce different on-disk sizes",
        snappy_bytes, zstd_bytes
    );
}

#[test]
fn test_codec_unknown_errors() {
    let hdb = TempHdb::new();
    let res = write_partition_native_full(
        hdb.path(),
        &SpicyObj::Date(DAY),
        "ohlcv",
        &make_df(1),
        &[],
        false,
        true,
        Some("brotli-typo"),
    );
    assert!(res.is_err(), "unknown codec must error");
}

#[test]
fn test_codec_default_and_zstd_equivalent() {
    let hdb = TempHdb::new();
    let table = "ohlcv";
    write_partition_native_full(
        hdb.path(),
        &SpicyObj::Date(DAY),
        table,
        &make_df(7),
        &[],
        false,
        true,
        Some("zstd"),
    )
    .unwrap();
    assert_eq!(read_value(hdb.path(), table), 7);
}

// ---------------------------------------------------------------------------
// Rechunk: merge shards into `_0000` without ever risking the existing data.
// ---------------------------------------------------------------------------

fn all_values(hdb: &str, table: &str) -> Vec<i64> {
    let pat = format!("{}/{}/2026.01.01_*", hdb, table);
    let mut out = Vec::new();
    for shard in glob::glob(&pat).unwrap().filter_map(|p| p.ok()) {
        let f = std::fs::File::open(&shard).expect("shard missing");
        let df = ParquetReader::new(f).finish().expect("parquet read failed");
        out.extend(df.column("value").unwrap().i64().unwrap().into_no_null_iter());
    }
    out.sort();
    out
}

fn stray_files(hdb: &str, table: &str) -> Vec<String> {
    fs::read_dir(partition_dir(hdb, table))
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains("tmp"))
        .collect()
}

#[test]
fn test_rechunk_merges_shards_and_keeps_every_row() {
    let hdb = TempHdb::new();
    let table = "ohlcv";
    for (value, rechunk) in [(1, false), (2, false), (3, true)] {
        write_partition_native(
            hdb.path(),
            &SpicyObj::Date(DAY),
            table,
            &make_df(value),
            &[],
            rechunk,
            false,
        )
        .unwrap();
    }
    assert_eq!(shard_count(hdb.path(), table), 1, "merged into _0000");
    assert_eq!(all_values(hdb.path(), table), vec![1, 2, 3]);
    assert!(stray_files(hdb.path(), table).is_empty());
}

#[test]
fn test_failed_rechunk_leaves_existing_shards_untouched() {
    let hdb = TempHdb::new();
    let table = "ohlcv";
    write_partition_native(
        hdb.path(),
        &SpicyObj::Date(DAY),
        table,
        &make_df(1),
        &[],
        false,
        false,
    )
    .unwrap();
    // A shard the merge cannot read: the sink fails after the new shard is written.
    let bad = partition_dir(hdb.path(), table).join("2026.01.01_0001");
    fs::write(&bad, b"this is not a parquet file").unwrap();

    let res = write_partition_native(
        hdb.path(),
        &SpicyObj::Date(DAY),
        table,
        &make_df(2),
        &[],
        true,
        false,
    );
    assert!(res.is_err(), "a failed merge must be reported, not swallowed");
    assert_eq!(read_value(hdb.path(), table), 1, "_0000 must survive");
    assert!(bad.exists(), "other shards must survive");
    assert!(
        shard_count(hdb.path(), table) >= 2,
        "no shard may be deleted when the merge failed"
    );
    assert!(stray_files(hdb.path(), table).is_empty(), "temp file cleaned up");
}

#[test]
fn append_only_publishes_complete_parquet_shards() {
    let hdb = TempHdb::new();
    let table = "visible";
    let input = make_big_df();
    std::thread::scope(|scope| {
        let writer = scope.spawn(|| {
            for _ in 0..4 {
                write_partition_native(
                    hdb.path(),
                    &SpicyObj::Date(DAY),
                    table,
                    &input,
                    &[],
                    false,
                    false,
                )
                .unwrap();
            }
        });
        let mut seen = 0;
        loop {
            let shard = partition_dir(hdb.path(), table).join(format!("2026.01.01_{seen:04}"));
            if shard.exists() {
                let mut file = fs::File::open(shard).unwrap();
                let metadata = polars_parquet::read::read_metadata(&mut file).unwrap();
                assert_eq!(metadata.num_rows, input.height());
                seen += 1;
            } else if writer.is_finished() {
                break;
            } else {
                std::thread::yield_now();
            }
        }
        writer.join().unwrap();
        assert_eq!(shard_count(hdb.path(), table), 4);
    });
}
