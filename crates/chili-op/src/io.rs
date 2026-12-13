use polars::{
    chunked_array::ops::SortMultipleOptions,
    io::{
        SerReader, SerWriter,
        csv::read::{CsvParseOptions, CsvReadOptions},
        parquet::write::{BatchedWriter, ParquetCompression, ParquetWriteOptions},
    },
    lazy::{
        dsl::col,
        frame::{LazyFrame, ScanArgsParquet},
    },
    prelude::{
        AnyValue, Categories, Column, CsvWriter, DataFrame, Engine, FileWriteFormat, IntoLazy,
        JsonFormat, JsonReader, JsonWriter, ParquetReader, ParquetWriter, PlRefPath, PlSmallStr,
        Scalar, SinkDestination, SinkTarget, UnifiedSinkArgs,
    },
};
use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    str::FromStr,
    sync::{Arc, RwLock},
};

use polars::{
    datatypes::{DataType, Field, TimeUnit},
    prelude::{Schema, SchemaRef},
};
use polars_parquet::write::ZstdLevel;
use std::sync::LazyLock;

use chili_core::{ArgType, SpicyError, SpicyObj, SpicyResult, scan_mapped_parquet, validate_args};

/// Cache `fs::canonicalize` results for HDB paths (invariant for process lifetime).
static CANON_CACHE: LazyLock<RwLock<HashMap<String, PathBuf>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

fn canon_cached(hdb_path: &str) -> SpicyResult<PathBuf> {
    if let Ok(cache) = CANON_CACHE.read()
        && let Some(p) = cache.get(hdb_path)
    {
        return Ok(p.clone());
    }
    // Slow path: canonicalize and insert.
    let canon = fs::canonicalize(hdb_path).map_err(|e| SpicyError::Err(e.to_string()))?;
    if let Ok(mut cache) = CANON_CACHE.write() {
        cache.insert(hdb_path.to_string(), canon.clone());
    }
    Ok(canon)
}

use crate::util;

// path, has_header, separator, ignore_errors, dtypes
pub fn read_csv(args: &[&SpicyObj]) -> SpicyResult<SpicyObj> {
    validate_args(
        args,
        &[
            ArgType::StrOrSym,
            ArgType::Boolean,
            ArgType::Str,
            ArgType::Boolean,
            ArgType::Any,
        ],
    )?;

    let file = args[0].str()?;
    let has_header = args[1].to_bool()?;
    let separator = args[2].str()?;
    let ignore_errors = args[3].to_bool()?;
    let dtypes = args[4];

    let mut schema_ref: Option<SchemaRef> = None;
    let mut columns = None;

    // support dict only, as slice of datatype could fail
    if dtypes.is_dict() && dtypes.size() > 0 {
        let dict = dtypes.dict().unwrap();
        let mut fields: Vec<Field> = Vec::with_capacity(dtypes.size());
        let mut cols: Vec<PlSmallStr> = Vec::with_capacity(dtypes.size());
        for i in 0..dtypes.size() {
            let (key, value) = dict.get_index(i).unwrap();
            fields.push(Field::new(
                key.into(),
                map_str_to_polars_dtype(value.str()?)?,
            ));
            cols.push(key.into());
        }
        let schema: Schema = fields.into_iter().collect();
        schema_ref = Some(schema.into());
        columns = Some(Arc::from(cols));
    }

    let parse_options = CsvParseOptions::default()
        .with_separator(separator.as_bytes()[0])
        .with_missing_is_null(true)
        .with_try_parse_dates(true);

    let df = CsvReadOptions::default()
        .with_has_header(has_header)
        .with_schema_overwrite(schema_ref)
        .with_ignore_errors(ignore_errors)
        .with_columns(columns)
        .with_parse_options(parse_options)
        .try_into_reader_with_file_path(Some(file.into()))
        .map_err(|e| SpicyError::EvalErr(e.to_string()))?
        .finish()
        .map_err(|e| SpicyError::EvalErr(e.to_string()))?;

    Ok(SpicyObj::DataFrame(df))
}

// path, dtypes
pub fn read_json(args: &[&SpicyObj]) -> SpicyResult<SpicyObj> {
    validate_args(args, &[ArgType::StrOrSym, ArgType::Any])?;

    let file = args[0].str().unwrap();
    let dtypes = args[1];

    let mut schema_ref: Option<SchemaRef> = None;

    // support dict only, as slice of datatype could fail
    if dtypes.is_dict() && dtypes.size() > 0 {
        let dict = dtypes.dict().unwrap();
        let mut fields: Vec<Field> = Vec::with_capacity(dtypes.size());
        let mut cols: Vec<String> = Vec::with_capacity(dtypes.size());
        for i in 0..dtypes.size() {
            let (key, value) = dict.get_index(i).unwrap();
            fields.push(Field::new(
                key.into(),
                map_str_to_polars_dtype(value.str()?)?,
            ));
            cols.push(key.to_owned());
        }
        let schema: Schema = fields.into_iter().collect();
        schema_ref = Some(schema.into());
    }

    let mut file = File::open(file).map_err(|e| SpicyError::Err(e.to_string()))?;
    let mut reader = JsonReader::new(&mut file);
    let df = if let Some(schema) = schema_ref {
        reader = reader.with_schema_overwrite(&schema);
        reader
            .finish()
            .map_err(|e| SpicyError::Err(e.to_string()))?
    } else {
        reader
            .finish()
            .map_err(|e| SpicyError::Err(e.to_string()))?
    };

    Ok(SpicyObj::DataFrame(df))
}

// file, n_rows, rechunk, columns
pub fn read_parquet(args: &[&SpicyObj]) -> SpicyResult<SpicyObj> {
    validate_args(
        args,
        &[
            ArgType::StrOrSym,
            ArgType::Int,
            ArgType::Boolean,
            ArgType::Any,
        ],
    )?;
    let file = args[0].str().unwrap();
    let n_rows = args[1].to_i64().unwrap();
    let rechunk = args[2].to_bool().unwrap();
    let columns = if args[3].size() > 0 {
        match args[3] {
            SpicyObj::Symbol(s) | SpicyObj::String(s) => vec![col(s)],
            SpicyObj::Series(series) => match series.dtype() {
                DataType::String => series
                    .str()
                    .unwrap()
                    .iter()
                    .map(|s| col(s.unwrap_or("")))
                    .collect(),
                DataType::Categorical(_, _) => series
                    .cat32()
                    .unwrap()
                    .iter_str()
                    .map(|s| col(s.unwrap_or("")))
                    .collect(),
                _ => vec![],
            },
            _ => vec![],
        }
    } else {
        vec![]
    };
    let mut args = ScanArgsParquet {
        cache: false,
        ..Default::default()
    };
    if n_rows > 0 {
        args.n_rows = Some(n_rows as usize);
    }
    if rechunk {
        args.rechunk = rechunk;
    }
    let mut lazy_df = scan_parquet_input(file, args)?;
    if !columns.is_empty() {
        lazy_df = lazy_df.select(columns);
    }
    lazy_df
        .collect()
        .map_err(|e| SpicyError::EvalErr(e.to_string()))
        .map(SpicyObj::DataFrame)
}

fn scan_parquet_input(file: &str, args: ScanArgsParquet) -> SpicyResult<LazyFrame> {
    let path = PlRefPath::new(file);
    // Polars expands patterns and directories, infers Hive fields for
    // directory scans, and handles URIs through its own path reader.
    if path.has_scheme() || path.as_str().contains(['*', '?', '[']) || path.as_std_path().is_dir() {
        LazyFrame::scan_parquet(path, args).map_err(parquet_error)
    } else {
        scan_mapped_parquet([path.as_std_path()], args, file)
    }
}

// file path
pub fn read_txt(args: &[&SpicyObj]) -> SpicyResult<SpicyObj> {
    validate_args(args, &[ArgType::StrOrSym])?;
    let file_path = args[0].str().unwrap();
    let contents = fs::read_to_string(file_path).map_err(|e| SpicyError::Err(e.to_string()))?;
    Ok(SpicyObj::String(contents))
}

// file path, df, sep
pub fn write_csv(args: &[&SpicyObj]) -> SpicyResult<SpicyObj> {
    validate_args(args, &[ArgType::StrOrSym, ArgType::DataFrame, ArgType::Str])?;
    let file = args[0].str().unwrap();
    let df = args[1].df().unwrap();
    let sep = args[2].str().unwrap();
    if sep.len() > 1 || !sep.is_ascii() {
        return Err(SpicyError::Err(format!(
            "expect len 1 ascii string, got '{}'",
            sep
        )));
    }
    let sep = sep.as_bytes()[0];

    let mut file = File::create(file)
        .map_err(|e| SpicyError::Err(format!("failed to create file '{}': {}", file, e)))?;

    CsvWriter::new(&mut file)
        .with_separator(sep)
        .finish(&mut df.clone())
        .map_err(|e| SpicyError::Err(e.to_string()))?;
    Ok(SpicyObj::Null)
}

// file path, df
pub fn write_json(args: &[&SpicyObj]) -> SpicyResult<SpicyObj> {
    validate_args(args, &[ArgType::StrOrSym, ArgType::DataFrame])?;
    let file = args[0].str().unwrap();
    let df = args[1].df().unwrap();
    let mut file = File::create(file)
        .map_err(|e| SpicyError::Err(format!("failed to create file '{}': {}", file, e)))?;
    JsonWriter::new(&mut file)
        .with_json_format(JsonFormat::JsonLines)
        .finish(&mut df.clone())
        .map_err(|e| SpicyError::Err(e.to_string()))?;
    Ok(SpicyObj::Null)
}

// file, df, compress level
pub fn write_parquet(args: &[&SpicyObj]) -> SpicyResult<SpicyObj> {
    validate_args(args, &[ArgType::StrOrSym, ArgType::DataFrame, ArgType::Int])?;

    let file = args[0].str()?;
    let df = args[1].df()?;
    let level = args[2].to_i64()?;

    if !(1..=22).contains(&level) {
        Err(SpicyError::Err(
            "Invalid compression level: valid compression level 1-22".to_owned(),
        ))
    } else {
        let level =
            ZstdLevel::try_new(level as i32).map_err(|e| SpicyError::Err(e.to_string()))?;
        // Match Python Polars' native write_parquet path: an ordered streaming
        // sink, rather than the eager writer's chunk preparation. Open a local
        // File ourselves to preserve wparquet's existing path semantics.
        let output = File::create(file).map_err(|e| SpicyError::Err(e.to_string()))?;
        let sink_file = output.try_clone().map_err(|e| SpicyError::Err(e.to_string()))?;
        let writable = polars::io::utils::file::Writable::Local(sink_file);
        let target = SinkTarget::Dyn(polars::lazy::dsl::SpecialEq::new(Arc::new(
            std::sync::Mutex::new(Some(writable)),
        )));
        let options = ParquetWriteOptions {
            compression: ParquetCompression::Zstd(Some(level)),
            ..Default::default()
        };
        df.clone()
            .lazy()
            .sink(
                SinkDestination::File { target },
                FileWriteFormat::Parquet(Arc::new(options)),
                UnifiedSinkArgs::default(),
            )
            .and_then(|lf| lf.collect_with_engine(Engine::Streaming))
            .map_err(|e| SpicyError::Err(e.to_string()))?;
        output
            .metadata()
            .map(|m| SpicyObj::I64(m.len() as i64))
            .map_err(|e| SpicyError::Err(e.to_string()))
    }
}

// hdb_path, partition, table, df, columns, rechunk, overwrite
pub fn write_partition(args: &[&SpicyObj]) -> SpicyResult<SpicyObj> {
    validate_args(
        args,
        &[
            ArgType::StrOrSym,
            ArgType::Any,
            ArgType::Sym,
            ArgType::DataFrame,
            ArgType::SymOrSyms,
            ArgType::Boolean,
            ArgType::Boolean,
        ],
    )?;
    let hdb_path = args[0].str().unwrap();
    let partition = args[1];
    let table_name = args[2].str().unwrap();
    let df = args[3].df().unwrap();
    let columns = args[4].to_str_vec().unwrap();
    let rechunk = *args[5].bool().unwrap();
    let overwrite = *args[6].bool().unwrap();
    write_partition_native_full(
        hdb_path,
        partition,
        table_name,
        df,
        &columns,
        rechunk,
        overwrite,
        None,
    )
}

// hdb_path, partition, table, df, columns, rechunk, overwrite, compression
pub fn write_partition_custom(args: &[&SpicyObj]) -> SpicyResult<SpicyObj> {
    validate_args(
        args,
        &[
            ArgType::StrOrSym,
            ArgType::Any,
            ArgType::Sym,
            ArgType::DataFrame,
            ArgType::SymOrSyms,
            ArgType::Boolean,
            ArgType::Boolean,
            ArgType::Any,
        ],
    )?;
    let hdb_path = args[0].str().unwrap();
    let partition = args[1];
    let table_name = args[2].str().unwrap();
    let df = args[3].df().unwrap();
    let columns = args[4].to_str_vec().unwrap();
    let rechunk = *args[5].bool().unwrap();
    let overwrite = *args[6].bool().unwrap();
    let compression: Option<String> = match args[7] {
        SpicyObj::Null => None,
        o => o.str().ok().map(|s| s.to_string()),
    };
    write_partition_native_full(
        hdb_path,
        partition,
        table_name,
        df,
        &columns,
        rechunk,
        overwrite,
        compression.as_deref(),
    )
}

pub fn write_partition_native(
    hdb_path: &str,
    partition: &SpicyObj,
    table_name: &str,
    df: &polars::prelude::DataFrame,
    sort_columns: &[&str],
    rechunk: bool,
    overwrite: bool,
) -> SpicyResult<SpicyObj> {
    write_partition_native_full(
        hdb_path,
        partition,
        table_name,
        df,
        sort_columns,
        rechunk,
        overwrite,
        None,
    )
}

fn partition_io_error(action: &str, path: &Path, error: impl std::fmt::Display) -> SpicyError {
    SpicyError::Err(format!("{action} '{}': {error}", path.display()))
}

fn partition_tempfile(directory: &Path) -> SpicyResult<tempfile::NamedTempFile> {
    let mut builder = tempfile::Builder::new();
    builder.prefix(".chili-partition-");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(fs::Permissions::from_mode(0o666));
    }
    builder
        .tempfile_in(directory)
        .map_err(|e| partition_io_error("create temporary partition file in", directory, e))
}

fn sync_partition_file(file: &File, path: &Path) -> SpicyResult<()> {
    // Rust uses F_FULLFSYNC on Apple.
    file.sync_all()
        .map_err(|e| partition_io_error("sync", path, e))
}

#[cfg(unix)]
fn sync_partition_directory(path: &Path) -> SpicyResult<()> {
    let result = File::open(path).and_then(|directory| {
        #[cfg(target_vendor = "apple")]
        {
            use std::os::fd::AsRawFd;
            // Sync directory metadata with fsync; the file supplies the device flush.
            loop {
                // SAFETY: directory owns this descriptor for the duration of the call.
                if unsafe { libc::fsync(directory.as_raw_fd()) } == 0 {
                    break Ok(());
                }
                let error = std::io::Error::last_os_error();
                if error.kind() != std::io::ErrorKind::Interrupted {
                    break Err(error);
                }
            }
        }
        #[cfg(not(target_vendor = "apple"))]
        directory.sync_all()
    });
    result.map_err(|e| partition_io_error("sync directory", path, e))
}

#[cfg(not(unix))]
fn sync_partition_directory(_path: &Path) -> SpicyResult<()> {
    // Directory fsync is available on the Unix storage path.
    Ok(())
}

fn partition_table_dir(hdb_path: &Path, table_name: &str) -> SpicyResult<PathBuf> {
    let table_path = hdb_path.join(table_name);
    if !table_path.exists() {
        match fs::create_dir(&table_path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(partition_io_error("create table directory", &table_path, e)),
        }
    }
    if !table_path.is_dir() {
        return Err(SpicyError::Err(format!(
            "{} is not a directory",
            table_path.display()
        )));
    }
    Ok(table_path)
}

fn ensure_partition_schema(table_path: &Path, df: &DataFrame, overwrite: bool) -> SpicyResult<()> {
    let schema_path = table_path.join("schema");
    let validate_schema = if schema_path.exists() {
        true
    } else {
        let mut schema = partition_tempfile(table_path)?;
        util::write_parquet_to_file(
            schema.as_file_mut(),
            &df.clear(),
            None,
            ParquetCompression::default(),
        )?;
        sync_partition_file(schema.as_file(), schema.path())?;
        match schema.persist_noclobber(&schema_path) {
            Ok(file) => {
                sync_partition_directory(table_path)?;
                if let Some(parent) = table_path.parent() {
                    sync_partition_directory(parent)?;
                }
                #[cfg(target_vendor = "apple")]
                sync_partition_file(&file, &schema_path)?;
                #[cfg(not(target_vendor = "apple"))]
                drop(file);
                false
            }
            Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => true,
            Err(e) => return Err(partition_io_error("publish schema", &schema_path, e.error)),
        }
    };
    if validate_schema {
        let f = File::open(&schema_path).map_err(|e| SpicyError::Err(e.to_string()))?;
        #[cfg(unix)]
        if overwrite {
            sync_partition_file(&f, &schema_path)?;
        }
        let schema_df = ParquetReader::new(f)
            .finish()
            .map_err(|e| SpicyError::Err(e.to_string()))?;
        if !schema_df.get_column_names().eq(&df.get_column_names()) {
            return Err(SpicyError::Err(format!(
                "Column names mismatch:\n\
                   - expected: {:?}\n\
                   - got:      {:?}",
                schema_df.get_column_names(),
                df.get_column_names()
            )));
        }
        let mut err_msg = String::new();
        schema_df
            .columns()
            .iter()
            .zip(df.columns().iter())
            .for_each(|(col0, col1)| {
                if col0.dtype() != col1.dtype() {
                    err_msg.push_str(&format!(
                        "Column '{}' has different data type: expected {:?}, got {:?}",
                        col0.name(),
                        col0.dtype(),
                        col1.dtype()
                    ));
                }
            });
        if !err_msg.is_empty() {
            return Err(SpicyError::Err(err_msg));
        }
    }
    Ok(())
}

fn publish_partition_overwrite(
    tmp: tempfile::NamedTempFile,
    final_path: &Path,
    existing_sub_parts: &[PathBuf],
) -> SpicyResult<()> {
    let table_path = final_path.parent().expect("shard path has a parent");
    sync_partition_file(tmp.as_file(), tmp.path())?;
    let published = tmp
        .persist(final_path)
        .map_err(|e| partition_io_error("publish partition", final_path, e.error))?;
    sync_partition_directory(table_path)?;
    // The table directory itself may have been created by this or an earlier write.
    if let Some(parent) = table_path.parent() {
        sync_partition_directory(parent)?;
    }
    #[cfg(target_vendor = "apple")]
    sync_partition_file(&published, final_path)?;
    #[cfg(not(target_vendor = "apple"))]
    drop(published);

    let mut removed_shards = false;
    for path in existing_sub_parts {
        if path != final_path {
            match fs::remove_file(path) {
                Ok(()) => removed_shards = true,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(partition_io_error("remove old shard", path, e)),
            }
        }
    }
    if removed_shards {
        sync_partition_directory(table_path)?;
        #[cfg(target_vendor = "apple")]
        sync_partition_file(&published, final_path)?;
    }
    Ok(())
}

/// Write one date or year partition from already ordered batches.
/// A full row group is emitted as soon as it is available.
pub struct OrderedPartitionWriter {
    partition: SpicyObj,
    path: PathBuf,
    row_group_rows: usize,
    overwrite: bool,
    codec: ParquetCompression,
    data: Option<OrderedPartitionData>,
    tmp: tempfile::NamedTempFile,
    failed: bool,
}

struct OrderedPartitionData {
    schema: DataFrame,
    pending: DataFrame,
    writer: BatchedWriter<File>,
}

impl OrderedPartitionWriter {
    pub fn new(
        hdb_path: &str,
        partition: &SpicyObj,
        table: &str,
        row_group_rows: usize,
        overwrite: bool,
        compression: Option<&str>,
    ) -> SpicyResult<Self> {
        if row_group_rows == 0 {
            return Err(SpicyError::Err("row_group_rows must be positive".into()));
        }
        if !matches!(partition, SpicyObj::Date(_) | SpicyObj::I64(1000..=3999)) {
            return Err(SpicyError::Err(
                "partition must be a date or year from 1000 to 3999".into(),
            ));
        }
        let codec = util::parse_parquet_compression(compression)?;
        let table_path = partition_table_dir(&canon_cached(hdb_path)?, table)?;
        Ok(Self {
            partition: partition.clone(),
            path: table_path.join(partition.to_string()),
            row_group_rows,
            overwrite,
            codec,
            data: None,
            tmp: partition_tempfile(&table_path)?,
            failed: false,
        })
    }

    pub fn write_batch(&mut self, batch: DataFrame) -> SpicyResult<()> {
        let result = self.write_batch_inner(batch);
        self.failed |= result.is_err();
        result
    }

    fn write_batch_inner(&mut self, mut batch: DataFrame) -> SpicyResult<()> {
        let (name, value) = match self.partition {
            SpicyObj::Date(day) => ("date", Scalar::new(DataType::Date, AnyValue::Date(day))),
            SpicyObj::I64(year) => ("year", Scalar::new(DataType::Int64, AnyValue::Int64(year))),
            _ => unreachable!("partition validated at construction"),
        };
        if batch.get_column_index(name).is_none() {
            let column = Column::new_scalar(name.into(), value, batch.height());
            batch.insert_column(0, column).map_err(parquet_error)?;
        }
        if self.data.is_none() {
            let schema = batch.clear();
            let file = self.tmp.as_file().try_clone().map_err(|err| {
                partition_io_error("duplicate staged shard", self.tmp.path(), err)
            })?;
            let writer = ParquetWriter::new(file)
                .with_compression(self.codec.clone())
                .batched(schema.schema())
                .map_err(parquet_error)?;
            self.data = Some(OrderedPartitionData {
                pending: schema.clear(),
                schema,
                writer,
            });
        }
        let data = self.data.as_mut().expect("writer initialized above");
        if batch.schema() != data.schema.schema() {
            return Err(SpicyError::Err(
                "partition batches must have the same schema".into(),
            ));
        }
        let mut start = 0;
        while start < batch.height() {
            let remaining = self.row_group_rows - data.pending.height();
            let count = remaining.min(batch.height() - start);
            data.pending
                .vstack_mut_owned(batch.slice(start as i64, count))
                .map_err(parquet_error)?;
            start += count;
            if data.pending.height() == self.row_group_rows {
                data.flush_group()?;
            }
        }
        Ok(())
    }

    pub fn finish(self) -> SpicyResult<u64> {
        if self.failed {
            return Err(SpicyError::Err(
                "cannot publish after a batch write failed".into(),
            ));
        }
        let mut data = self.data.ok_or_else(|| {
            SpicyError::Err(
                "partition write requires at least one batch to supply the schema".into(),
            )
        })?;
        data.flush_group()?;
        let size = data.writer.finish().map_err(parquet_error)?;
        drop(data.writer);
        let table_path = self.path.parent().expect("partition path has a parent");
        ensure_partition_schema(table_path, &data.schema, self.overwrite)?;
        let existing = partition_shards(&self.path)?;
        if self.overwrite {
            let final_path = partition_shard_path(&self.path, 0);
            publish_partition_overwrite(self.tmp, &final_path, &existing)?;
        } else {
            let start = existing
                .iter()
                .filter_map(|shard| {
                    shard
                        .file_name()?
                        .to_str()?
                        .rsplit_once('_')?
                        .1
                        .parse::<u16>()
                        .ok()
                })
                .max()
                .map_or(0, |index| usize::from(index) + 1);
            publish_partition_append(self.tmp, &self.path, start)?;
        }
        Ok(size)
    }
}

impl OrderedPartitionData {
    fn flush_group(&mut self) -> SpicyResult<()> {
        if self.pending.height() > 0 {
            let mut group = std::mem::replace(&mut self.pending, self.schema.clear());
            // BatchedWriter emits one row group per aligned Arrow chunk.
            group.rechunk_mut_par();
            self.writer.write_batch(&group).map_err(parquet_error)?;
        }
        Ok(())
    }
}

fn parquet_error(err: polars::error::PolarsError) -> SpicyError {
    SpicyError::EvalErr(err.to_string())
}

fn partition_shards(path: &Path) -> SpicyResult<Vec<PathBuf>> {
    glob::glob(&format!("{}_*", path.display()))
        .map_err(|err| SpicyError::Err(err.to_string()))?
        .map(|path| path.map_err(|err| SpicyError::Err(err.to_string())))
        .collect()
}

fn partition_shard_path(path: &Path, index: usize) -> PathBuf {
    let mut filename = path
        .file_name()
        .expect("partition has a name")
        .to_os_string();
    filename.push(format!("_{index:04}"));
    path.with_file_name(filename)
}

fn publish_partition_append(
    mut tmp: tempfile::NamedTempFile,
    path: &Path,
    start: usize,
) -> SpicyResult<()> {
    sync_partition_file(tmp.as_file(), tmp.path())?;
    for index in start..10000 {
        let shard = partition_shard_path(path, index);
        match tmp.persist_noclobber(&shard) {
            Ok(file) => {
                let table_path = path.parent().expect("partition path has a parent");
                sync_partition_directory(table_path)?;
                if let Some(parent) = table_path.parent() {
                    sync_partition_directory(parent)?;
                }
                #[cfg(target_vendor = "apple")]
                sync_partition_file(&file, &shard)?;
                drop(file);
                return Ok(());
            }
            Err(err) if err.error.kind() == std::io::ErrorKind::AlreadyExists => tmp = err.file,
            Err(err) => return Err(partition_io_error("publish partition", &shard, err.error)),
        }
    }
    Err(SpicyError::Err(
        "Exceed maximum sub partition number 9999".into(),
    ))
}

// path, partition, table, batches, row group rows, overwrite, compression
pub fn write_partition_batches(args: &[&SpicyObj]) -> SpicyResult<SpicyObj> {
    let rows = usize::try_from(args[4].to_i64()?)
        .map_err(|_| SpicyError::Err("row_group_rows must be positive".into()))?;
    let compression = match args[6] {
        SpicyObj::Null => None,
        codec => Some(codec.str()?),
    };
    let mut writer = OrderedPartitionWriter::new(
        args[0].str()?,
        args[1],
        args[2].str()?,
        rows,
        args[5].to_bool()?,
        compression,
    )?;
    for batch in args[3].list()? {
        writer.write_batch(batch.df()?.clone())?;
    }
    Ok(SpicyObj::I64(writer.finish()? as i64))
}

/// `write_partition_native` with optional parquet codec (`wparc`).
///
/// On overwrite, sync the replacement before renaming it into the partition.
/// Temporary files are hidden from the partition glob.
/// `compression`: codec name; `None` uses zstd.
#[allow(clippy::too_many_arguments)]
pub fn write_partition_native_full(
    hdb_path: &str,
    partition: &SpicyObj,
    table_name: &str,
    df: &polars::prelude::DataFrame,
    sort_columns: &[&str],
    rechunk: bool,
    overwrite: bool,
    compression: Option<&str>,
) -> SpicyResult<SpicyObj> {
    let codec = util::parse_parquet_compression(compression)?;
    let sort_options = SortMultipleOptions::default();
    let hdb_path = canon_cached(hdb_path)?;

    // Smaller row groups when sorted so parquet min/max stats enable pruning.
    let row_group_size: Option<usize> = if !sort_columns.is_empty() {
        let n_rows = df.height();
        let target = (n_rows / 16).clamp(1024, 32768);
        Some(target)
    } else {
        None
    };

    let mut column_names = df.get_column_names_owned();
    let mut lf = df.clone().lazy();
    if !sort_columns.is_empty() {
        lf = lf.sort(sort_columns.to_vec(), sort_options.clone());
    }

    let par_str = match partition {
        SpicyObj::Date(_) => {
            if !column_names.contains(&"date".into()) {
                column_names.insert(0, "date".into());
                lf = lf.with_column(partition.as_expr().unwrap().alias("date"));
                lf = lf.select(column_names.into_iter().map(col).collect::<Vec<_>>());
            }
            partition.to_string()
        }
        SpicyObj::I64(year) => {
            if *year >= 1000 && *year <= 3999 {
                if !column_names.contains(&"year".into()) {
                    column_names.insert(0, "year".into());
                    lf = lf.with_column(partition.as_expr().unwrap().alias("year"));
                    lf = lf.select(column_names.into_iter().map(col).collect::<Vec<_>>());
                }
                year.to_string()
            } else {
                return Err(SpicyError::Err(format!(
                    "Requires year between 1000 and 3999, got '{}'",
                    year
                )));
            }
        }
        SpicyObj::Null => {
            let table_path = hdb_path.join(table_name);
            if table_path.exists() && table_path.is_dir() {
                return Err(SpicyError::Err(format!(
                    "{} is a directory, cannot write single dataframe to it",
                    table_name
                )));
            } else {
                if table_path.exists() && !overwrite {
                    return Err(SpicyError::Err(format!(
                        "{} already exists, skip writing as overwrite is false",
                        table_name
                    )));
                }
                return util::write_parquet_to_filepath_full(
                    table_path.to_string_lossy().as_ref(),
                    df,
                    None,
                    codec.clone(),
                )
                .map(|size| SpicyObj::I64(size as i64));
            }
        }
        _ => {
            return Err(SpicyError::Err(format!(
                "Requires date or i64 or 0n as partition, got '{}'",
                partition.get_type_name()
            )));
        }
    };

    let df = lf
        .collect()
        .map_err(|e| SpicyError::EvalErr(e.to_string()))?;

    let table_path = partition_table_dir(&hdb_path, table_name)?;
    let par_path = table_path.join(&par_str);
    ensure_partition_schema(&table_path, &df, overwrite)?;

    let existing_sub_parts = partition_shards(&par_path)?;

    // Overwrite: write tmp shard, rename into _0000, then drop other shards.
    // Never delete-first (crash window would leave an empty partition).
    if overwrite {
        let final_path = par_path.with_file_name(format!("{par_str}_0000"));
        let mut tmp = partition_tempfile(&table_path)?;
        let size = util::write_parquet_to_file(tmp.as_file_mut(), &df, row_group_size, codec)?;
        publish_partition_overwrite(tmp, &final_path, &existing_sub_parts)?;
        return Ok(SpicyObj::I64(size as i64));
    }

    if existing_sub_parts.is_empty() {
        let sub_par_path = format!("{}_0000", par_path.display());
        util::write_parquet_to_filepath_full(&sub_par_path, &df, row_group_size, codec.clone())
            .map(|size| SpicyObj::I64(size as i64))
    } else {
        let mut par = existing_sub_parts.len();
        let mut sub_par_path = format!("{}_{:04}", par_path.display(), par);
        while PathBuf::from_str(&sub_par_path).unwrap().exists() && par < 10000 {
            par += 1;
            sub_par_path = format!("{}_{:04}", par_path.display(), par);
        }
        if par == 10000 {
            Err(SpicyError::Err(
                "Exceed maximum sub partition number 9999".to_string(),
            ))
        } else {
            let size = util::write_parquet_to_filepath_full(
                &sub_par_path,
                &df,
                row_group_size,
                codec.clone(),
            )?;
            if rechunk {
                // Same convention as the overwrite branch: a per-partition temp
                // name with a dot after the date stem, so `{date}_*` never
                // matches it and concurrent rechunks of other partitions do not
                // share a file.
                let final_path = format!("{}_0000", par_path.display());
                let tmp_path = format!("{}.tmp_rechunk", par_path.display());
                let mut merged = Vec::with_capacity(existing_sub_parts.len() + 1);
                for shard in partition_shards(&par_path)? {
                    let metadata = fs::metadata(&shard)
                        .map_err(|err| partition_io_error("inspect shard", &shard, err))?;
                    if !metadata.is_dir() && metadata.len() > 0 {
                        merged.push(shard);
                    }
                }
                merged.sort_unstable();
                let file_format =
                    FileWriteFormat::Parquet(Arc::new(ParquetWriteOptions::default()));
                let mut rechunk_lf =
                    scan_mapped_parquet(&merged, ScanArgsParquet::default(), &par_str)?;
                if !sort_columns.is_empty() {
                    rechunk_lf = rechunk_lf.sort(sort_columns.to_vec(), sort_options);
                }
                // The shards are only replaced once the merged file is fully
                // written: a failed sink leaves the partition exactly as it was.
                let sunk = rechunk_lf
                    .sink(
                        SinkDestination::File {
                            target: SinkTarget::Path(PlRefPath::new(&tmp_path)),
                        },
                        file_format,
                        UnifiedSinkArgs::default(),
                    )
                    .and_then(|lf| lf.collect());
                if let Err(e) = sunk {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(SpicyError::EvalErr(format!(
                        "rechunk of partition '{}' failed, shards left untouched: {}",
                        par_str, e
                    )));
                }
                // Replace `_0000` atomically, then remove the other inputs
                // that contributed to this merge.
                fs::rename(&tmp_path, &final_path).map_err(|e| SpicyError::Err(e.to_string()))?;
                for path in merged {
                    if path.to_string_lossy() != final_path {
                        fs::remove_file(path).map_err(|e| SpicyError::Err(e.to_string()))?;
                    }
                }
                Ok(SpicyObj::I64(size as i64))
            } else {
                Ok(SpicyObj::I64(size as i64))
            }
        }
    }
}

// file path, txt, append
pub fn write_txt(args: &[&SpicyObj]) -> SpicyResult<SpicyObj> {
    validate_args(args, &[ArgType::StrOrSym, ArgType::Str, ArgType::Boolean])?;
    let file_path = args[0].str().unwrap();
    let contents = args[1].str().unwrap();
    let append = args[2].bool().unwrap();
    let mut file = OpenOptions::new()
        .write(true)
        .append(*append)
        .create(true)
        .open(file_path)
        .map_err(|e| SpicyError::Err(e.to_string()))?;
    file.write_all(contents.as_bytes())
        .map_err(|e| SpicyError::Err(e.to_string()))?;
    Ok(SpicyObj::Null)
}

pub fn map_str_to_polars_dtype(s: &str) -> SpicyResult<DataType> {
    match DATATYPE_MAP.get(s) {
        Some(data_type) => Ok(data_type.clone()),
        None => Err(SpicyError::EvalErr(format!(
            "Not supported data type '{}'",
            s
        ))),
    }
}

static DATATYPE_MAP: LazyLock<HashMap<String, DataType>> = LazyLock::new(|| {
    [
        ("bool".to_owned(), DataType::Boolean),
        ("u8".to_owned(), DataType::UInt8),
        ("u16".to_owned(), DataType::UInt16),
        ("u32".to_owned(), DataType::UInt32),
        ("u64".to_owned(), DataType::UInt64),
        ("i8".to_owned(), DataType::Int8),
        ("i16".to_owned(), DataType::Int16),
        ("i32".to_owned(), DataType::Int32),
        ("i64".to_owned(), DataType::Int64),
        ("i128".to_owned(), DataType::Int128),
        ("f32".to_owned(), DataType::Float32),
        ("f64".to_owned(), DataType::Float64),
        ("date".to_owned(), DataType::Date),
        (
            "timestamp".to_owned(),
            DataType::Datetime(TimeUnit::Nanoseconds, None),
        ),
        (
            "datetime".to_owned(),
            DataType::Datetime(TimeUnit::Milliseconds, None),
        ),
        ("time".to_owned(), DataType::Time),
        (
            "duration".to_owned(),
            DataType::Duration(TimeUnit::Nanoseconds),
        ),
        (
            "sym".to_owned(),
            DataType::Categorical(Categories::global(), Categories::global().mapping()),
        ),
        (
            "cat".to_owned(),
            DataType::Categorical(Categories::global(), Categories::global().mapping()),
        ),
        ("str".to_owned(), DataType::String),
    ]
    .into_iter()
    .collect()
});

pub fn h_del(args: &[&SpicyObj]) -> SpicyResult<SpicyObj> {
    validate_args(args, &[ArgType::StrOrSym])?;
    let filepath = args[0].str().unwrap();
    fs::remove_file(filepath)
        .map_err(|e| SpicyError::Err(e.to_string()))
        .map(|_| SpicyObj::Null)
}

pub fn exists(args: &[&SpicyObj]) -> SpicyResult<SpicyObj> {
    validate_args(args, &[ArgType::StrOrSym])?;
    let path = args[0].str().unwrap();
    Ok(SpicyObj::Boolean(
        Path::new(path)
            .try_exists()
            .map_err(|e| SpicyError::Err(e.to_string()))?,
    ))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn explicit_parquet_scan_keeps_opened_file_during_atomic_replace() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shard.parquet");
        let replacement = dir.path().join("replacement.parquet");
        let mut before = polars::df!("value" => (0i64..4096).collect::<Vec<_>>()).unwrap();
        let mut after = polars::df!("value" => [-1i64]).unwrap();
        ParquetWriter::new(File::create(&path).unwrap())
            .finish(&mut before)
            .unwrap();
        ParquetWriter::new(File::create(&replacement).unwrap())
            .finish(&mut after)
            .unwrap();
        assert!(fs::metadata(&path).unwrap().len() > fs::metadata(&replacement).unwrap().len());

        let args = ScanArgsParquet {
            cache: false,
            ..Default::default()
        };
        let mut scan = scan_parquet_input(path.to_str().unwrap(), args).unwrap();
        scan.collect_schema().unwrap();
        fs::rename(&replacement, &path).unwrap();
        let snapshot = scan.collect().unwrap();
        assert!(snapshot.equals(&before));

        let fresh = read_parquet(&[
            &SpicyObj::String(path.to_str().unwrap().to_owned()),
            &SpicyObj::I64(0),
            &SpicyObj::Boolean(false),
            &SpicyObj::Null,
        ])
        .unwrap();
        assert!(fresh.df().unwrap().equals(&after));
    }
}
