use std::{
    env,
    io::{Read, Write},
    net::{TcpStream, ToSocketAddrs},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, LazyLock, mpsc},
    time::Duration,
};

use crate::{errors::SpicyError, errors::SpicyResult, obj::SpicyObj};
use log::{debug, error, info, warn};
use polars::{
    frame::DataFrame,
    prelude::{DataType, IntoColumn, IntoSeries, TimeZone},
    series::Series,
};
use regex::Regex;

use crate::{
    ConnType, EngineState, Stack,
    engine_state::{Outbound, ReadWrite, RegisteredHandle, ReplyError},
    serde6, serde9,
};

const SEQ_MAGIC: [u8; 8] = [255, 0, 0, 0, 0, 0, 0, 0];
const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];

/// File writer whose explicit flush synchronizes data on the original file
/// description. Errors propagate: reopening and retrying can hide lost writes
/// and would discard the sequence log's advisory lock.
struct SyncFile {
    file: std::fs::File,
}

impl Write for SyncFile {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.file.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        // Rust's sync_data handles interrupted syscalls on the same descriptor.
        self.file.sync_data()
    }
}

impl Read for SyncFile {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.file.read(buf)
    }
}

/// True when the file starts with gzip magic (`1f 8b`). Rewinds to offset 0.
pub fn file_starts_with_gzip(file: &mut std::fs::File) -> Result<bool, SpicyError> {
    use std::io::{Read, Seek, SeekFrom};

    file.seek(SeekFrom::Start(0))
        .map_err(|e| SpicyError::Err(e.to_string()))?;
    let mut magic = [0u8; 2];
    let is_gzip = match file.read_exact(&mut magic) {
        Ok(()) => magic == GZIP_MAGIC,
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => false,
        Err(e) => return Err(SpicyError::OsErr(e.to_string())),
    };
    file.seek(SeekFrom::Start(0))
        .map_err(|e| SpicyError::Err(e.to_string()))?;
    Ok(is_gzip)
}

/// Detect the [`ConnType`] of an already-open file by inspecting its size
/// and magic header bytes. Supports whole-file gzip sequence archives.
///
/// - Empty file → `ConnType::New`
/// - Non-empty with `[255, 0, 0, 0]` magic prefix (plain or inside gzip) → `ConnType::Sequence`
/// - Anything else → `ConnType::File`
///
/// The file cursor is left at the position right after the header read
/// (byte 4 for plain `Sequence`/`File` with ≥ 8 bytes, unchanged for `New` or gzip).
pub fn detect_conn_type(file: &mut std::fs::File) -> Result<ConnType, SpicyError> {
    use std::io::Read;

    let metadata = file
        .metadata()
        .map_err(|e| SpicyError::Err(e.to_string()))?;
    if metadata.len() == 0 {
        return Ok(ConnType::New);
    }
    if file_starts_with_gzip(file)? {
        use flate2::read::GzDecoder;
        let probe = file
            .try_clone()
            .map_err(|e| SpicyError::Err(e.to_string()))?;
        let mut decoder = GzDecoder::new(probe);
        let mut header = [0u8; 8];
        return match decoder.read_exact(&mut header) {
            Ok(()) if header == SEQ_MAGIC => Ok(ConnType::Sequence),
            Ok(()) => Ok(ConnType::File),
            Err(_) => Ok(ConnType::File),
        };
    }
    if metadata.len() < 8 {
        return Ok(ConnType::File);
    }
    let mut header = [0u8; 4];
    file.read_exact(&mut header)
        .map_err(|e| SpicyError::Err(format!("failed to read header, error: {}", e)))?;
    if [255, 0, 0, 0] == header {
        Ok(ConnType::Sequence)
    } else {
        Ok(ConnType::File)
    }
}

/// Walk sequence frames on any reader positioned after the 8-byte magic header.
/// `total_size` is the on-disk byte length for plain files (`None` for gzip streams).
fn count_seq_messages_on_reader(
    reader: &mut dyn Read,
    must_deserialize: bool,
    strict: bool,
    total_size: Option<u64>,
) -> Result<(i64, u64), SpicyError> {
    use std::io::ErrorKind;

    let mut count: i64 = 0;
    let mut valid_size: u64 = 8;
    loop {
        if let Some(total) = total_size
            && valid_size >= total
        {
            break;
        }
        let mut header = [0u8; 16];
        // With a compressed stream there is no known decompressed length.
        // Only EOF before the first byte is a clean end of the sequence.
        let mut start = 0;
        if total_size.is_none() {
            match reader.read(&mut header[..1]) {
                Ok(0) => break,
                Ok(_) => start = 1,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(SpicyError::OsErr(format!(
                        "read frame at {valid_size}: {e}"
                    )));
                }
            }
        }
        match reader.read_exact(&mut header[start..]) {
            Ok(()) => {}
            Err(e) if !strict && e.kind() == ErrorKind::UnexpectedEof => break,
            Err(e) => {
                return Err(SpicyError::Err(format!(
                    "failed to read frame header at offset {}: {}",
                    valid_size, e
                )));
            }
        }
        let msg_size = u64::from_le_bytes(header[..8].try_into().unwrap());
        if msg_size == 0 {
            if strict {
                return Err(SpicyError::Err(format!(
                    "zero-length frame at offset {}",
                    valid_size
                )));
            }
            break;
        }
        // A frame cannot be longer than what is left of the file: a corrupt
        // length is a tear, never an allocation.
        if let Some(total) = total_size
            && msg_size > total.saturating_sub(valid_size + 16)
        {
            if strict {
                return Err(SpicyError::Err(format!(
                    "truncated frame payload at offset {} (expected {} bytes, only {} remain)",
                    valid_size,
                    msg_size,
                    total.saturating_sub(valid_size + 16)
                )));
            }
            break;
        }
        if must_deserialize {
            let buffer = match read_len_from(reader, msg_size) {
                Ok(b) => b,
                Err(e) => {
                    if strict || e.kind() != ErrorKind::UnexpectedEof {
                        return Err(SpicyError::Err(format!(
                            "failed to read frame payload at offset {} (expected {} bytes): {}",
                            valid_size, msg_size, e
                        )));
                    }
                    break;
                }
            };
            if let Err(e) = decode_guarded("tick log", || {
                crate::serde9::deserialize(&buffer, &mut 0)
            }) {
                if strict {
                    return Err(SpicyError::Err(format!(
                        "corrupt frame at offset {} (message #{}): {}",
                        valid_size, count, e
                    )));
                }
                // The frame is structurally complete (length and payload both
                // read), so it is not a torn tail: replay skips it and applies
                // what follows. Ending the walk here would make callers truncate
                // every valid frame after it.
                warn!(
                    "undecodable frame at offset {} (message #{}), keeping it: {}",
                    valid_size, count, e
                );
            }
        } else {
            let mut discard = reader.take(msg_size);
            match std::io::copy(&mut discard, &mut std::io::sink()) {
                Ok(n) if n == msg_size => {}
                Ok(n) if strict => {
                    return Err(SpicyError::Err(format!(
                        "truncated frame payload at offset {} (expected {} bytes, got {})",
                        valid_size, msg_size, n
                    )));
                }
                Ok(_) => break,
                Err(e) => {
                    return Err(SpicyError::Err(format!(
                        "failed to read past frame at offset {}: {}",
                        valid_size, e
                    )));
                }
            }
        }
        count += 1;
        valid_size += msg_size + 16;
    }
    Ok((count, valid_size))
}

/// Open a decompressed sequence reader after the 8-byte magic header.
fn open_sequence_payload_reader(
    file: std::fs::File,
    gzip: bool,
) -> Result<Box<dyn Read>, SpicyError> {
    use std::io::Read;

    let mut reader: Box<dyn Read> = if gzip {
        Box::new(flate2::read::MultiGzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let mut magic = [0u8; 8];
    reader
        .read_exact(&mut magic)
        .map_err(|e| SpicyError::Err(format!("failed to read sequence header: {}", e)))?;
    if magic != SEQ_MAGIC {
        return Err(SpicyError::Err("not a sequence file".to_string()));
    }
    Ok(reader)
}

/// Count valid messages in a plain or gzip whole-file sequence archive.
pub fn count_sequence_file_messages(
    path: &str,
    must_deserialize: bool,
    strict: bool,
) -> Result<(i64, u64, bool), SpicyError> {
    use std::fs;
    use std::io::{Seek, SeekFrom};

    let mut file = fs::OpenOptions::new()
        .read(true)
        .open(path)
        .map_err(|e| SpicyError::Err(format!("failed to open file '{}': {}", path, e)))?;
    if file
        .metadata()
        .map_err(|e| SpicyError::Err(e.to_string()))?
        .len()
        == 0
    {
        return Ok((0, 0, false));
    }
    let gzip = file_starts_with_gzip(&mut file)?;
    let count_file = file
        .try_clone()
        .map_err(|e| SpicyError::Err(e.to_string()))?;
    let mut reader = open_sequence_payload_reader(count_file, gzip)?;
    let total_size = if gzip {
        None
    } else {
        Some(
            file.metadata()
                .map_err(|e| SpicyError::Err(e.to_string()))?
                .len(),
        )
    };
    let (count, valid_size) =
        count_seq_messages_on_reader(&mut reader, must_deserialize, strict, total_size)?;
    if !gzip {
        file.seek(SeekFrom::Start(0))
            .map_err(|e| SpicyError::Err(e.to_string()))?;
    }
    Ok((count, valid_size, gzip))
}

/// Walk the frames of a sequence file and count valid messages.
///
/// The file must be positioned right after the 8-byte magic header (i.e.
/// at byte 8). Each frame is `[8-byte size][8-byte timestamp][payload]`.
///
/// When `must_deserialize` is `true`, every payload is decoded with
/// `serde9::deserialize`; a decode failure stops the walk (the frame is
/// considered torn/corrupt). When `false`, payloads are skipped via read.
///
/// Returns `(message_count, valid_byte_size)` where `valid_byte_size`
/// includes the 8-byte magic header and all complete frames.
pub fn count_seq_messages(
    file: &mut std::fs::File,
    must_deserialize: bool,
) -> Result<(i64, u64), SpicyError> {
    let total_size = file
        .metadata()
        .map_err(|e| SpicyError::Err(e.to_string()))?
        .len();
    count_seq_messages_on_reader(file, must_deserialize, false, Some(total_size))
}

/// Strict variant of [`count_seq_messages`]: returns `Err` on any corrupt or
/// truncated frame instead of silently stopping. Use this when you want to
/// surface corruption to the caller rather than tolerating it.
pub fn count_seq_messages_strict(
    file: &mut std::fs::File,
    must_deserialize: bool,
) -> Result<(i64, u64), SpicyError> {
    let total_size = file
        .metadata()
        .map_err(|e| SpicyError::Err(e.to_string()))?
        .len();
    count_seq_messages_on_reader(file, must_deserialize, true, Some(total_size))
}

/// A repair must never race the owner of a live sequence file.
pub(crate) fn lock_log(file: &std::fs::File, path: &str) -> Result<(), SpicyError> {
    file.try_lock().map_err(|error| match error {
        std::fs::TryLockError::WouldBlock => {
            SpicyError::Err(format!("'{}' is open for writing in another process", path))
        }
        std::fs::TryLockError::Error(e) => SpicyError::OsErr(format!("cannot lock '{path}': {e}")),
    })
}

/// Sync directory entries on Unix after publishing or removing files.
#[cfg(unix)]
pub fn sync_directory(path: &std::path::Path) -> std::io::Result<()> {
    std::fs::File::open(path).and_then(|directory| {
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
    })
}

#[cfg(not(unix))]
pub fn sync_directory(_path: &std::path::Path) -> std::io::Result<()> {
    // Directory fsync is available on the Unix storage path.
    Ok(())
}

/// Restore a dated gzip archive once, without replacing an existing writer's file.
fn restore_tick_archive(path: &str) -> SpicyResult<()> {
    use std::{fs::File, io::ErrorKind, path::Path};
    let dest = Path::new(path);
    let error = |e: std::io::Error| SpicyError::OsErr(format!("restore '{path}': {e}"));
    if dest.try_exists().map_err(error)? {
        return Ok(());
    }
    let archive = match File::open(format!("{path}.gz")) {
        Ok(f) => f,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(error(e)),
    };
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(parent).map_err(error)?;
    std::io::copy(&mut flate2::read::MultiGzDecoder::new(archive), &mut tmp).map_err(error)?;
    let (mut input, mut magic) = (tmp.reopen().map_err(error)?, [0; 8]);
    input.read_exact(&mut magic).map_err(error)?;
    if magic != SEQ_MAGIC {
        return Err(SpicyError::Err(format!(
            "invalid sequence archive '{path}.gz'"
        )));
    }
    count_seq_messages_strict(&mut input, false)?;
    drop(input);
    tmp.as_file().sync_all().map_err(error)?;
    match tmp.persist_noclobber(dest) {
        Ok(published) => {
            sync_directory(parent).map_err(error)?;
            #[cfg(target_vendor = "apple")]
            published.sync_all().map_err(error)?;
            drop(published);
        }
        Err(e) if e.error.kind() == ErrorKind::AlreadyExists => {}
        Err(e) => return Err(error(e.error)),
    }
    Ok(())
}

pub fn prepare_file_writer(path: &str) -> Result<(Box<dyn ReadWrite>, ConnType, i64), SpicyError> {
    prepare_writer(path, false)
}

pub(crate) fn prepare_writer(
    path: &str,
    tick: bool,
) -> SpicyResult<(Box<dyn ReadWrite>, ConnType, i64)> {
    use std::fs;
    use std::io::{Read, Seek, SeekFrom};
    if tick {
        restore_tick_archive(path)?;
    }
    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|e| SpicyError::Err(e.to_string()))?;
    // Re-read the length and header under the lock. A previous owner may
    // have finished writing between inspection and acquisition.
    let locked = tick || detect_conn_type(&mut file)? != ConnType::File;
    if locked {
        lock_log(&file, path)?;
    }
    if file
        .metadata()
        .map_err(|e| SpicyError::OsErr(e.to_string()))?
        .len()
        == 0
    {
        let rw: Box<dyn ReadWrite> = Box::new(SyncFile { file });
        return Ok((rw, ConnType::New, 0));
    }

    if file_starts_with_gzip(&mut file)? {
        if tick {
            return Err(SpicyError::Err(format!(
                "'{path}' is a read-only gzip archive, specify its plain log path"
            )));
        }
        drop(file);
        let (count, _, _) = count_sequence_file_messages(path, false, false)?;
        let file = fs::OpenOptions::new()
            .read(true)
            .open(path)
            .map_err(|e| SpicyError::Err(e.to_string()))?;
        let rw: Box<dyn ReadWrite> = Box::new(SyncFile {
            file,
        });
        return Ok((rw, ConnType::Sequence, count));
    }

    let conn_type = detect_conn_type(&mut file)?;
    if !locked && conn_type == ConnType::Sequence {
        return Err(SpicyError::Err(format!(
            "'{path}' changed while opening, retry"
        )));
    }
    if tick && conn_type != ConnType::Sequence {
        return Err(SpicyError::Err(format!("not a sequence file '{path}'")));
    }
    let msg_count = if conn_type == ConnType::Sequence {
        // detect_conn_type read 4 bytes; skip the remaining 4 of the 8-byte magic header
        let mut pad = [0u8; 4];
        file.read_exact(&mut pad)
            .map_err(|e| SpicyError::Err(format!("failed to read header, error: {}", e)))?;
        if pad != [0; 4] {
            return Err(SpicyError::Err(format!(
                "invalid sequence header in '{path}'"
            )));
        }
        let (count, valid_size) = count_seq_messages(&mut file, false)?;
        // Truncate any torn/partial trailing frame so new writes start
        // right after the last valid message.
        file.set_len(valid_size)
            .map_err(|e| SpicyError::Err(format!("failed to truncate file, error: {}", e)))?;
        file.seek(SeekFrom::Start(valid_size))
            .map_err(|e| SpicyError::Err(format!("failed to seek, error: {}", e)))?;
        count
    } else {
        file.seek(SeekFrom::End(0))
            .map_err(|e| SpicyError::Err(format!("failed to seek to end of file, error: {}", e)))?;
        0
    };
    let rw: Box<dyn ReadWrite> = Box::new(SyncFile {
        file,
    });
    Ok((rw, conn_type, msg_count))
}

pub fn unpack_socket(socket: &str) -> Result<(String, String, String, String), SpicyError> {
    let sockets = socket.splitn(4, ":").collect::<Vec<&str>>();
    if sockets.len() < 2 {
        return Err(SpicyError::EvalErr(
            "Required at least a host and a port".to_string(),
        ));
    }
    let host = if sockets[0].is_empty() {
        "localhost"
    } else {
        sockets[0]
    };
    let port = sockets[1];

    if port.is_empty() {
        return Err(SpicyError::EvalErr(
            "Required a port, got empty port".to_string(),
        ));
    }

    let password = if sockets.len() == 4 && !sockets[3].is_empty() {
        sockets[3].to_string()
    } else {
        env::var("CHILI_IPC_TOKEN").unwrap_or_default()
    };

    let user = if sockets.len() >= 3 && !sockets[2].is_empty() {
        sockets[2].to_string()
    } else {
        whoami::username().unwrap_or_default()
    };

    Ok((host.to_string(), port.to_string(), user, password))
}

pub fn send_auth(
    stream: &mut TcpStream,
    user: &str,
    password: &str,
    version: u8,
) -> Result<u8, SpicyError> {
    let mut buf = format!("{}:{}", user, password).as_bytes().to_vec();
    // version 9 for chili ipc format
    buf.push(version);
    buf.push(0);
    stream
        .write_all(&buf)
        .map_err(|e| SpicyError::Err(e.to_string()))?;
    let mut version = [0u8; 1];
    stream.read_exact(&mut version).map_err(|e| match e.kind() {
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut => {
            SpicyError::Err("handshake timed out, no reply from the server".to_owned())
        }
        _ => SpicyError::Err("authentication failed, wrong credentials".to_owned()),
    })?;
    Ok(version[0])
}

/// Connect to `host:port`, trying each resolved address with `timeout`.
pub fn connect_with_timeout(
    host: &str,
    port: &str,
    timeout: Duration,
) -> Result<TcpStream, SpicyError> {
    let addrs = format!("{}:{}", host, port)
        .to_socket_addrs()
        .map_err(|e| SpicyError::Err(e.to_string()))?;
    let mut last_err = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(s) => return Ok(s),
            Err(e) => last_err = Some(e),
        }
    }
    Err(SpicyError::Err(match last_err {
        Some(e) => e.to_string(),
        None => format!("could not resolve '{}:{}'", host, port),
    }))
}

pub fn read_q_msg(
    rw: &mut dyn ReadWrite,
    length: usize,
    compression_mode: u8,
) -> Result<SpicyObj, SpicyError> {
    let vec = read_exact_len(rw, length)?;
    // The body is fully consumed from here on, so a decode failure — including
    // a panic on hostile bytes in the unchecked decompress/deserialize paths —
    // leaves the stream in sync and is reported as an error.
    decode_guarded("q ipc", || {
        if compression_mode == 1 || compression_mode == 2 {
            let width = if compression_mode == 1 { 4 } else { 8 };
            let prefix = vec.get(..width).ok_or_else(|| {
                SpicyError::DeserializationErr("q ipc: compressed message too short".into())
            })?;
            let total = if width == 4 {
                u32::from_le_bytes(prefix.try_into().unwrap()) as usize
            } else {
                usize::try_from(u64::from_le_bytes(prefix.try_into().unwrap())).map_err(|_| {
                    SpicyError::DeserializationErr("q ipc: uncompressed length too large".into())
                })?
            };
            let mut de_vec = try_zeroed(q_uncompressed_body_len(total, vec.len())?)?;
            serde6::decompress(&vec, &mut de_vec, width);
            Ok(serde6::deserialize(&de_vec, &mut 0, false)?)
        } else {
            Ok(serde6::deserialize(&vec, &mut 0, false)?)
        }
    })
}

/// Run a decode step over a fully-read buffer, turning a panic into an error.
fn decode_guarded(
    what: &str,
    f: impl FnOnce() -> Result<SpicyObj, SpicyError>,
) -> Result<SpicyObj, SpicyError> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(res) => res,
        Err(payload) => Err(SpicyError::DeserializationErr(format!(
            "{}: malformed message ({})",
            what,
            panic_payload_message(payload)
        ))),
    }
}

pub fn read_chili_ipc_msg(rw: &mut dyn ReadWrite, length: usize) -> Result<SpicyObj, SpicyError> {
    let vec = read_exact_len(rw, length)?;
    decode_guarded("chili ipc", || serde9::deserialize(&vec, &mut 0))
}

pub fn read_q_table_name(msg: &[u8]) -> Result<String, SpicyError> {
    if msg[0] != 0 {
        return Err(SpicyError::Err(format!(
            "Expected mixed list message, got type {}",
            msg[0]
        )));
    }
    if msg[2..6] != [3, 0, 0, 0] {
        return Err(SpicyError::Err(format!(
            "Expected mixed list message with 3 items, got {} items",
            u32::from_le_bytes(msg[3..7].try_into().unwrap())
        )));
    }
    if msg[6] == 245 || msg[6] == 10 {
        let mut pos = 6;
        match msg[6] {
            245 => {
                pos += 1;
                while msg[pos] != 0 {
                    pos += 1;
                }
                pos += 1;
            }
            10 => {
                let size = u32::from_le_bytes(msg[8..12].try_into().unwrap());
                pos = 12 + size as usize;
            }
            _ => unreachable!(),
        }
        let table_name = serde6::deserialize(msg, &mut pos, false)?;
        Ok(table_name.str()?.to_string())
    } else {
        Err(SpicyError::Err(
            "The first item is not a (symbol|string)".to_string(),
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MessageType {
    Async = 0,
    Sync = 1,
    Response = 2,
}

impl MessageType {
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(MessageType::Async),
            1 => Some(MessageType::Sync),
            2 => Some(MessageType::Response),
            _ => None,
        }
    }
}

/// Decode an 8-byte q IPC header: `(type, total length incl. header, compression)`.
/// The bytes are peer-controlled: an unknown message type or a total length
/// below the header size is an error, never a panic.
pub fn decode_header6(header: &[u8; 8]) -> SpicyResult<(MessageType, usize, u8)> {
    let message_type = MessageType::from_u8(header[1]).ok_or_else(|| {
        SpicyError::DeserializationErr(format!("q ipc: unknown message type {}", header[1]))
    })?;
    let len = u32::from_le_bytes(header[4..].try_into().unwrap()) as usize
        + ((header[3] as usize).wrapping_shl(32));
    if len < 8 {
        return Err(SpicyError::DeserializationErr(format!(
            "q ipc: message length {} is shorter than its header",
            len
        )));
    }
    Ok((message_type, len, header[2]))
}

/// Decode a 16-byte chili IPC header: `(type, payload length)`.
pub fn decode_header9(header: &[u8; 16]) -> SpicyResult<(MessageType, usize)> {
    let message_type = MessageType::from_u8(header[1]).ok_or_else(|| {
        SpicyError::DeserializationErr(format!("chili ipc: unknown message type {}", header[1]))
    })?;
    let len = u64::from_le_bytes(header[8..].try_into().unwrap());
    let len = usize::try_from(len).map_err(|_| {
        SpicyError::DeserializationErr(format!("chili ipc: message length {} too large", len))
    })?;
    Ok((message_type, len))
}

/// Read exactly `len` bytes whose length came off the wire. The buffer grows
/// with the bytes that actually arrive (capped up-front reservation), so a
/// hostile length cannot make the process allocate — and abort on — memory
/// the peer never sends.
pub fn read_exact_len(rw: &mut dyn ReadWrite, len: usize) -> SpicyResult<Vec<u8>> {
    read_len_from(&mut *rw, len as u64).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            SpicyError::Err(format!("connection closed mid-message: {}", e))
        } else {
            SpicyError::Err(e.to_string())
        }
    })
}

/// `read_exact` for a length taken from untrusted bytes (a peer, a log file):
/// reserves at most 64 MiB up front and grows with the data that really
/// arrives. A short read is `UnexpectedEof`.
pub(crate) fn read_len_from(reader: &mut dyn Read, len: u64) -> std::io::Result<Vec<u8>> {
    const MAX_UPFRONT: u64 = 64 * 1024 * 1024;
    let mut vec = Vec::new();
    vec.try_reserve_exact(len.min(MAX_UPFRONT) as usize)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::OutOfMemory, e.to_string()))?;
    let n = reader.take(len).read_to_end(&mut vec)? as u64;
    if n != len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!("expected {} bytes, got {}", len, n),
        ));
    }
    Ok(vec)
}

/// Zeroed buffer of a wire-derived size; allocation failure is an error, not an abort.
fn try_zeroed(len: usize) -> SpicyResult<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|e| SpicyError::Err(format!("cannot allocate {} bytes: {}", len, e)))?;
    v.resize(len, 0);
    Ok(v)
}

/// kdb+ compression emits at most 257 bytes per 2-byte back-reference, so an
/// honest message never expands by more than this factor.
const Q_MAX_EXPANSION: usize = 256;

fn q_uncompressed_body_len(total: usize, compressed_len: usize) -> SpicyResult<usize> {
    let body = total.checked_sub(8).ok_or_else(|| {
        SpicyError::DeserializationErr(format!(
            "q ipc: uncompressed length {} is shorter than its header",
            total
        ))
    })?;
    if body > compressed_len.saturating_mul(Q_MAX_EXPANSION) {
        return Err(SpicyError::DeserializationErr(format!(
            "q ipc: uncompressed length {} is implausible for {} compressed bytes",
            total, compressed_len
        )));
    }
    Ok(body)
}

pub fn write_q_ipc_msg(
    rw: &mut Box<dyn ReadWrite>,
    buf: &[u8],
    message_type: MessageType,
) -> Result<(), std::io::Error> {
    // One write of the complete message; never compressed (see `serde6::q_message`).
    rw.write_all(&serde6::q_message(buf, message_type as u8, false))
}

/// A q Response frame (8-byte header + body) as one buffer.
fn q_response_frame(body: &[u8]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(body.len() + 8);
    buf.extend_from_slice(&[1, MessageType::Response as u8, 0, 0]);
    buf.extend_from_slice(&((body.len() + 8) as u32).to_le_bytes());
    buf.extend_from_slice(body);
    buf
}

/// Send a reply from a connection loop. It goes through the handle's single
/// serialized writer so it cannot interleave with `publish` frames on the same
/// socket; only a handle with no engine-side writer falls back to `own`.
fn send_reply(
    state: &EngineState,
    registration: &RegisteredHandle,
    own: &mut dyn ReadWrite,
    msg: Outbound,
) -> Result<(), std::io::Error> {
    match state.write_reply_for(registration.number, Some(registration.conn_id), msg) {
        Ok(()) => Ok(()),
        Err(ReplyError::Io(e)) => Err(e),
        Err(ReplyError::NoWriter(msg)) => match msg {
            Outbound::Chili(chunks, t) => write_chili_ipc_msg(own, &chunks, t),
            Outbound::Raw(bytes) => own.write_all(&bytes),
        },
    }
}

pub fn write_chili_ipc_msg(
    rw: &mut dyn ReadWrite,
    buf: &[Vec<u8>],
    message_type: MessageType,
) -> Result<(), std::io::Error> {
    let len = buf.iter().map(|v| v.len()).sum::<usize>();
    rw.write_all(&[1, message_type as u8, 0, 0, 0, 0, 0, 0])?;
    rw.write_all(&(len as u64).to_le_bytes())?;
    buf.iter().try_for_each(|v| rw.write_all(v))?;
    Ok(())
}

/// Relabel tz tag on a Datetime series without shifting physical timestamps.
fn relabel_datetime_tz(s: &Series, target_tz: Option<TimeZone>) -> Series {
    let name = s.name().clone();
    let DataType::Datetime(tu, _) = s.dtype() else {
        return s.clone();
    };
    let tu = *tu;
    let phys = s.to_physical_repr().into_owned();
    let i64ca = phys.i64().expect("datetime physical repr is i64");
    i64ca
        .clone()
        .into_datetime(tu, target_tz)
        .into_series()
        .with_name(name)
}

/// Ensure every column has the same length (and that matches `df.height()`).
/// Used by `drain` so a torn frame is never cleared before the caller can see it.
pub fn ensure_df_rectangular(df: &DataFrame) -> SpicyResult<()> {
    let cols = df.columns();
    if cols.is_empty() {
        return Ok(());
    }
    let expected = cols[0].len();
    let mut mismatched = Vec::new();
    for c in cols {
        if c.len() != expected {
            mismatched.push(format!("{}:{}", c.name(), c.len()));
        }
    }
    if !mismatched.is_empty() || df.height() != expected {
        let heights: Vec<String> = cols
            .iter()
            .map(|c| format!("{}:{}", c.name(), c.len()))
            .collect();
        return Err(SpicyError::Err(format!(
            "dataframe is not rectangular (height={}, columns=[{}]); refusing to drain",
            df.height(),
            heights.join(", ")
        )));
    }
    Ok(())
}

/// `DataFrame::extend` mutates columns left-to-right; a mid-column dtype error
/// leaves earlier columns grown and later ones short. We extend **in place**
/// (no clone on the success path). On failure, truncate columns back to the
/// pre-extend height via `head` so the target stays rectangular.
pub fn extend_df_atomic(df: &mut DataFrame, records: &DataFrame) -> SpicyResult<()> {
    let height_before = df.height();
    match df.extend(records) {
        Ok(()) => Ok(()),
        Err(e) => {
            if df.columns().iter().any(|c| c.len() != height_before) {
                // height cache is still `height_before` on failed extend; head
                // truncates each column to that length.
                *df = df.head(Some(height_before));
            }
            Err(SpicyError::Err(format!(
                "extend failed (target left unchanged): {e}"
            )))
        }
    }
}

/// Append only rows that survive a rolling limit. Build the result separately
/// so an extend error (including one after an earlier column succeeded) cannot
/// discard or modify the original table. Callers perform their usual input
/// conversion before this step, including conversion of discarded input rows.
pub(crate) fn bounded_append_df(
    df: &DataFrame,
    records: &DataFrame,
    n: usize,
) -> polars::prelude::PolarsResult<DataFrame> {
    let mut result = df.tail(Some(n.saturating_sub(records.height())));
    let records = records.tail(Some(n));
    // Keep extend even for an empty result/batch: it validates column count,
    // order, names and dtype compatibility when every row will be discarded.
    result.extend(&records)?;
    Ok(result)
}

/// Use trim-first for replacement batches and oversized tables. Ordinary
/// partial updates retain the in-place append path: building a separate result
/// would keep both full tables alive and increase copying and peak memory.
pub(crate) fn extend_df_bounded_atomic(
    df: &mut DataFrame,
    records: &DataFrame,
    n: usize,
) -> SpicyResult<()> {
    if records.height() >= n || df.height() > n {
        *df = bounded_append_df(df, records, n).map_err(|e| {
            SpicyError::Err(format!("extend failed (target left unchanged): {e}"))
        })?;
    } else {
        extend_df_atomic(df, records)?;
        if df.height() > n {
            *df = df.tail(Some(n));
        }
    }
    Ok(())
}

/// Cast incoming columns to match `target` dtypes (by name) before extend.
/// Avoids the common String→Categorical tear on symbol/fn-style columns.
pub fn coerce_extend_dtypes(target: &DataFrame, incoming: &DataFrame) -> SpicyResult<DataFrame> {
    let needs_cast = incoming.columns().iter().any(|c| {
        target
            .column(c.name())
            .map(|t| t.dtype() != c.dtype())
            .unwrap_or(false)
    });
    if !needs_cast {
        return Ok(incoming.clone());
    }

    let height = incoming.height();
    let cols = incoming
        .columns()
        .iter()
        .map(|c| {
            let Ok(t) = target.column(c.name()) else {
                return Ok(c.clone());
            };
            if c.dtype() == t.dtype() {
                return Ok(c.clone());
            }
            c.cast(t.dtype())
                .map_err(|e| {
                    SpicyError::Err(format!(
                        "cannot cast column '{}' from {} to {}: {}",
                        c.name(),
                        c.dtype(),
                        t.dtype(),
                        e
                    ))
                })
                .map(|s| s.into_column())
        })
        .collect::<SpicyResult<Vec<_>>>()?;
    DataFrame::new(height, cols).map_err(|e| SpicyError::Err(e.to_string()))
}

/// Relabel incoming datetime timezone tags to match `target` for `df.extend`.
///
/// Same time unit, different tz tag: relabel incoming columns to the target tag
/// without shifting physical timestamps. No-op when tags already match.
pub fn coerce_extend_tz(target: &DataFrame, incoming: &DataFrame) -> DataFrame {
    let needs_fix = incoming.columns().iter().any(|c| {
        let Ok(t) = target.column(c.name()) else {
            return false;
        };
        match (t.dtype(), c.dtype()) {
            (DataType::Datetime(tu_t, tz_t), DataType::Datetime(tu_i, tz_i)) => {
                tu_t == tu_i && tz_t != tz_i
            }
            _ => false,
        }
    });
    if !needs_fix {
        return incoming.clone();
    }

    let new_cols = incoming
        .columns()
        .iter()
        .map(|c| {
            let Ok(t) = target.column(c.name()) else {
                return c.clone();
            };
            match (t.dtype(), c.dtype()) {
                (DataType::Datetime(tu_t, tz_t), DataType::Datetime(tu_i, tz_i))
                    if tu_t == tu_i && tz_t != tz_i =>
                {
                    let s = c.as_materialized_series();
                    relabel_datetime_tz(s, tz_t.clone()).into_column()
                }
                _ => c.clone(),
            }
        })
        .collect::<Vec<_>>();
    DataFrame::new(incoming.height(), new_cols).expect("relabel preserves shape")
}

static RE_STYLE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\x1B\[[0-9;]*m").unwrap());

/// Result of an inbound IPC eval, including a wall-clock timeout (`0` = off).
#[derive(Debug)]
pub enum IpcEvalResult {
    Finished(SpicyResult<SpicyObj>),
    TimedOut,
}

fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_owned()
    }
}

/// Convert an unwinding evaluation panic into the normal engine error channel.
pub fn guard_eval<T>(context: &str, eval: impl FnOnce() -> SpicyResult<T>) -> SpicyResult<T> {
    match catch_unwind(AssertUnwindSafe(eval)) {
        Ok(result) => result,
        Err(payload) => {
            let msg = panic_payload_message(payload);
            error!("{context} panicked: {msg}");
            Err(SpicyError::EvalErr(format!("eval panicked: {msg}")))
        }
    }
}

/// Run inbound IPC eval, catching Rust panics so Sync still gets an error frame.
fn eval_ipc_catch_panic(
    state: &EngineState,
    stack: &mut Stack,
    query: &SpicyObj,
    src: &str,
    conn_id: Option<u64>,
) -> Option<SpicyResult<SpicyObj>> {
    let handle = stack.h;
    match guard_eval("IPC eval", || {
        Ok(state.eval_with_pre_hook_if(stack, query, src, || {
            conn_id.is_none_or(|id| state.is_conn_live(handle, id))
        }))
    }) {
        Ok(result) => result,
        Err(err) => Some(Err(err)),
    }
}

/// Run `eval_with_pre_hook` on a worker thread when `eval_timeout_ms` is set.
///
/// Panics during eval are caught and returned as `Finished(Err(...))` so a Sync
/// caller still receives a response (with or without a timeout).
pub fn eval_ipc_with_timeout(
    state: &Arc<EngineState>,
    user: &str,
    handle: i64,
    query: &SpicyObj,
    src: &str,
) -> IpcEvalResult {
    eval_ipc_for_connection(state, user, handle, query, src, None)
        .expect("unconditional evaluation")
}

fn eval_ipc_for_connection(
    state: &Arc<EngineState>,
    user: &str,
    handle: i64,
    query: &SpicyObj,
    src: &str,
    conn_id: Option<u64>,
) -> Option<IpcEvalResult> {
    let timeout_ms = state.eval_timeout_ms();
    if timeout_ms <= 0 {
        let mut stack = Stack::new(None, 0, handle, user);
        return eval_ipc_catch_panic(state, &mut stack, query, src, conn_id)
            .map(IpcEvalResult::Finished);
    }

    let (tx, rx) = mpsc::sync_channel(1);
    let state = Arc::clone(state);
    let query = query.clone();
    let src = src.to_owned();
    let user = user.to_owned();
    let slot = state.reserve_eval_slot(handle);
    std::thread::spawn(move || {
        // The worker may outlive the reader after a timeout and still use this.h.
        let _slot = slot;
        let mut stack = Stack::new(None, 0, handle, &user);
        let _ = tx.send(eval_ipc_catch_panic(
            &state, &mut stack, &query, &src, conn_id,
        ));
    });

    match rx.recv_timeout(Duration::from_millis(timeout_ms as u64)) {
        Ok(result) => result.map(IpcEvalResult::Finished),
        Err(mpsc::RecvTimeoutError::Timeout) => Some(IpcEvalResult::TimedOut),
        Err(mpsc::RecvTimeoutError::Disconnected) => Some(IpcEvalResult::Finished(Err(
            SpicyError::EvalErr("eval worker exited before returning".into()),
        ))),
    }
}

pub fn handle_q_conn(
    rw: &mut dyn ReadWrite,
    is_local: bool,
    handle: i64,
    state: Arc<EngineState>,
    user: &str,
    hold: Option<Arc<parking_lot::Mutex<crate::engine_state::HoldState>>>,
) {
    if let Some(registration) = state.registered_handle(handle) {
        handle_registered_q_conn(rw, is_local, registration, state, user, hold);
    }
}

pub(crate) fn handle_registered_q_conn(
    rw: &mut dyn ReadWrite,
    is_local: bool,
    registration: RegisteredHandle,
    state: Arc<EngineState>,
    user: &str,
    hold: Option<Arc<parking_lot::Mutex<crate::engine_state::HoldState>>>,
) {
    let handle = registration.number;
    // Runs on every exit, including an unwinding panic in the loop below.
    let cleanup = ConnCleanup {
        state: &state,
        user,
        registration,
    };
    if !cleanup.open() {
        return;
    }
    let mut header = [0u8; 8];
    loop {
        // little endian, msg type()
        if let Err(e) = rw.read_exact(&mut header) {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                info!("publisher disconnected, handle {}", handle);
            } else {
                error!(
                    "failed to read from publisher with error {}, disconnecting",
                    e
                );
            }
            break;
        }
        let (message_type, len, compression_mode) = match decode_header6(&header) {
            Ok(h) => h,
            Err(e) => {
                // Framing is lost: nothing after this header can be trusted.
                error!("handle {}: {}, disconnecting", handle, e);
                state.fire_on_bad_msg_hook(handle, &e.to_string(), None);
                break;
            }
        };
        let obj = match crate::read_q_msg(rw, len - 8, compression_mode) {
            Ok(obj) => obj,
            Err(e) => {
                let msg = e.to_string();
                state.fire_on_bad_msg_hook(handle, &msg, None);
                if message_type == MessageType::Sync
                    && send_reply(
                        &state,
                        &cleanup.registration,
                        rw,
                        Outbound::Raw(q_response_frame(
                            &serde6::serialize(&SpicyObj::Err(msg)).unwrap(),
                        )),
                    )
                    .is_err()
                {
                    break;
                }
                continue;
            }
        };

        // A frame read after a local close or shed is dropped, not evaluated.
        if !state.is_conn_live(handle, cleanup.registration.conn_id) {
            break;
        }

        // Subscriber hold mode: park Async frames until `.handle.release`.
        if message_type == MessageType::Async
            && let Some(hold) = hold.as_ref()
        {
            let mut st = hold.lock();
            if st.holding {
                st.frames.push(obj);
                continue;
            }
        }

        debug!("evaluate q IPC message: {:?}", obj);
        let src_path = if state.is_repl_use_chili_syntax() {
            format!("ipc{}.chi", handle)
        } else {
            format!("ipc{}.pep", handle)
        };
        let res = match eval_ipc_for_connection(
            &state,
            user,
            handle,
            &obj,
            &src_path,
            Some(cleanup.registration.conn_id),
        ) {
            None => break,
            Some(IpcEvalResult::Finished(res)) => res,
            Some(IpcEvalResult::TimedOut) => {
                let err = SpicyError::EvalErr(format!(
                    "eval timed out after {}ms",
                    state.eval_timeout_ms()
                ));
                if message_type == MessageType::Sync {
                    let err_msg = RE_STYLE.replace_all(&err.to_string(), "").to_string();
                    let err = serde6::serialize(&SpicyObj::Err(err_msg)).unwrap();
                    let _ = send_reply(
                        &state,
                        &cleanup.registration,
                        rw,
                        Outbound::Raw(q_response_frame(&err)),
                    );
                    state.drop_pending_subscribers(handle);
                } else {
                    error!("{}", err);
                }
                break;
            }
        };
        debug!("evaluated result: {:?}", res);

        if message_type == MessageType::Sync {
            match res {
                Ok(obj) => match serde6::serialize(&obj) {
                    Ok(v8) => {
                        let msg = serde6::q_message(&v8, MessageType::Response as u8, !is_local);
                        let _ = send_reply(&state, &cleanup.registration, rw, Outbound::Raw(msg));
                        // Subscribe handshake: go live only after Response is on the wire.
                        state.activate_subscribers(handle);
                    }
                    Err(e) => {
                        let err = serde6::serialize(&SpicyObj::Err(e.to_string())).unwrap();
                        let _ = send_reply(
                            &state,
                            &cleanup.registration,
                            rw,
                            Outbound::Raw(q_response_frame(&err)),
                        );
                        state.drop_pending_subscribers(handle);
                    }
                },
                Err(e) => {
                    let err_msg = RE_STYLE.replace_all(&e.to_string(), "").to_string();
                    state.fire_on_bad_msg_hook(handle, &err_msg, None);
                    let err = serde6::serialize(&SpicyObj::Err(err_msg)).unwrap();
                    let _ = send_reply(
                        &state,
                        &cleanup.registration,
                        rw,
                        Outbound::Raw(q_response_frame(&err)),
                    );
                    state.drop_pending_subscribers(handle);
                }
            }
        } else if let Err(e) = res {
            let msg = e.to_string();
            state.fire_on_bad_msg_hook(handle, &msg, None);
            error!("{}", e);
        }
    }
}

/// Connection teardown as a drop guard, so a panic anywhere in a connection
/// loop still disconnects the handle, releases its pending-subscribe buffer,
/// and fires the close hook and `on_disconnected` callback.
struct ConnCleanup<'a> {
    state: &'a EngineState,
    user: &'a str,
    registration: RegisteredHandle,
}

impl ConnCleanup<'_> {
    fn open(&self) -> bool {
        let handle = self.registration.number;
        let conn_id = Some(self.registration.conn_id);
        if self.state.conn_id(handle) != conn_id {
            return false;
        }
        self.state.fire_on_conn_open_hook(self.user, handle);
        self.state.conn_id(handle) == conn_id
    }
}

impl Drop for ConnCleanup<'_> {
    fn drop(&mut self) {
        finish_ipc_conn(self.state, self.user, &self.registration);
    }
}

fn finish_ipc_conn(state: &EngineState, user: &str, registration: &RegisteredHandle) {
    let handle = registration.number;
    let conn_id = registration.conn_id;
    // If `.handle.close` already removed the entry, the reader still holds
    // the slot and the close hook can safely receive the original number.
    if state
        .conn_id(handle)
        .is_some_and(|current| current != conn_id)
    {
        return;
    }
    state.fire_on_conn_close_hook(user, handle);
    if let Ok(Some(callback)) = state.disconnect_handle_for(handle, conn_id)
        && !callback.is_empty()
    {
        info!("calling '{}' function for handle {}", &callback, handle);
        let f = SpicyObj::MixedList(vec![
            SpicyObj::Symbol(callback.clone()),
            SpicyObj::I64(handle),
        ]);
        // This may run while unwinding: a second panic here would abort the
        // process, so a panicking callback is logged and not retried.
        let call = || match catch_unwind(AssertUnwindSafe(|| {
            state.eval(&mut Stack::default(), &f, "")
        })) {
            Ok(res) => res.map(Some),
            Err(payload) => {
                error!(
                    "'{}' function for handle {} panicked: {}",
                    &callback,
                    handle,
                    panic_payload_message(payload)
                );
                Ok(None)
            }
        };
        let mut res = call();
        let mut retry = 1;
        while res.is_err() {
            let delay = 2_u64.pow(retry);
            error!(
                "failed to call '{}' function for handle {}, retrying in {} seconds\n{}",
                &callback,
                handle,
                delay,
                res.err().unwrap(),
            );
            std::thread::sleep(Duration::from_secs(delay));
            if state.conn_id(handle) != Some(conn_id) {
                break;
            }
            res = call();
            if retry < 6 {
                retry += 1;
            }
        }
    }
}

pub fn handle_chili_conn(
    rw: &mut dyn ReadWrite,
    is_local: bool,
    handle: i64,
    state: Arc<EngineState>,
    user: &str,
    hold: Option<Arc<parking_lot::Mutex<crate::engine_state::HoldState>>>,
) {
    if let Some(registration) = state.registered_handle(handle) {
        handle_registered_chili_conn(rw, is_local, registration, state, user, hold);
    }
}

pub(crate) fn handle_registered_chili_conn(
    rw: &mut dyn ReadWrite,
    is_local: bool,
    registration: RegisteredHandle,
    state: Arc<EngineState>,
    user: &str,
    hold: Option<Arc<parking_lot::Mutex<crate::engine_state::HoldState>>>,
) {
    let handle = registration.number;
    // Runs on every exit, including an unwinding panic in the loop below.
    let cleanup = ConnCleanup {
        state: &state,
        user,
        registration,
    };
    if !cleanup.open() {
        return;
    }
    let mut header = [0u8; 16];
    loop {
        // little endian, msg type()
        if let Err(e) = rw.read_exact(&mut header) {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                info!("publisher disconnected, handle {}", handle);
            } else {
                error!(
                    "failed to read from publisher with error {}, disconnecting",
                    e
                );
            }
            break;
        }
        let (message_type, len) = match decode_header9(&header) {
            Ok(h) => h,
            Err(e) => {
                // Framing is lost: nothing after this header can be trusted.
                error!("handle {}: {}, disconnecting", handle, e);
                state.fire_on_bad_msg_hook(handle, &e.to_string(), None);
                break;
            }
        };
        let any = match crate::read_chili_ipc_msg(rw, len) {
            Ok(obj) => obj,
            Err(e) => {
                let msg = e.to_string();
                state.fire_on_bad_msg_hook(handle, &msg, None);
                if message_type == MessageType::Sync
                    && send_reply(
                        &state,
                        &cleanup.registration,
                        rw,
                        Outbound::Raw(serde9::serialize_err(&msg)),
                    )
                    .is_err()
                {
                    break;
                }
                continue;
            }
        };

        // A frame read after a local close or shed is dropped, not evaluated.
        if !state.is_conn_live(handle, cleanup.registration.conn_id) {
            break;
        }

        // Subscriber hold mode: park Async frames until `.handle.release`.
        if message_type == MessageType::Async
            && let Some(hold) = hold.as_ref()
        {
            let mut st = hold.lock();
            if st.holding {
                st.frames.push(any);
                continue;
            }
        }

        let src_path = if state.is_repl_use_chili_syntax() {
            format!("ipc{}.chi", handle)
        } else {
            format!("ipc{}.pep", handle)
        };
        debug!("eval chili IPC message: {:?}", any);
        let res = match eval_ipc_for_connection(
            &state,
            user,
            handle,
            &any,
            &src_path,
            Some(cleanup.registration.conn_id),
        ) {
            None => break,
            Some(IpcEvalResult::Finished(res)) => res,
            Some(IpcEvalResult::TimedOut) => {
                let err = SpicyError::EvalErr(format!(
                    "eval timed out after {}ms",
                    state.eval_timeout_ms()
                ));
                if message_type == MessageType::Sync {
                    let err_msg = RE_STYLE.replace_all(&err.to_string(), "").to_string();
                    let err = serde9::serialize_err(&err_msg);
                    let _ = send_reply(&state, &cleanup.registration, rw, Outbound::Raw(err));
                    state.drop_pending_subscribers(handle);
                } else {
                    error!("{}", err);
                }
                break;
            }
        };

        if message_type == MessageType::Sync {
            match res {
                Ok(obj) => match serde9::serialize(&obj, !is_local) {
                    Ok(v8) => {
                        let _ = send_reply(
                            &state,
                            &cleanup.registration,
                            rw,
                            Outbound::Chili(v8, MessageType::Response),
                        );
                        // Subscribe handshake: go live only after Response is on the wire.
                        state.activate_subscribers(handle);
                    }
                    Err(e) => {
                        let err = serde9::serialize_err(&e.to_string());
                        let _ = send_reply(&state, &cleanup.registration, rw, Outbound::Raw(err));
                        error!("failed to serialize response: {}", e);
                        state.drop_pending_subscribers(handle);
                    }
                },
                Err(e) => {
                    let err_msg = RE_STYLE.replace_all(&e.to_string(), "").to_string();
                    state.fire_on_bad_msg_hook(handle, &err_msg, None);
                    let err = serde9::serialize_err(&err_msg);
                    let _ = send_reply(&state, &cleanup.registration, rw, Outbound::Raw(err));
                    state.drop_pending_subscribers(handle);
                }
            }
        } else if let Err(e) = res {
            let msg = e.to_string();
            state.fire_on_bad_msg_hook(handle, &msg, None);
            error!("{}", e);
        }
    }
}

pub fn convert_list_to_df(list: &[SpicyObj], df: &DataFrame) -> Result<DataFrame, SpicyError> {
    let series = list
        .iter()
        .map(|args| args.as_series())
        .collect::<Result<Vec<Series>, SpicyError>>()?;
    if series.len() > df.width() {
        return Err(SpicyError::Err(
            "number of columns in list is greater than number of columns in dataframe".to_string(),
        ));
    }
    let height = series.first().map(|s| s.len()).unwrap_or(0);
    let target_cols = df.columns();
    let columns = series
        .into_iter()
        .enumerate()
        .map(|(i, s)| {
            let target = &target_cols[i];
            let mut s = if s.dtype() == target.dtype() {
                s
            } else {
                s.cast(target.dtype()).map_err(|e| {
                    SpicyError::Err(format!(
                        "cannot cast column '{}' from {} to {}: {}",
                        target.name(),
                        s.dtype(),
                        target.dtype(),
                        e
                    ))
                })?
            };
            Ok(s.rename(target.name().clone()).clone().into_column())
        })
        .collect::<Result<Vec<_>, SpicyError>>()?;
    DataFrame::new(height, columns).map_err(|e| SpicyError::Err(e.to_string()))
}

#[cfg(test)]
mod tz_coerce_tests {
    use super::coerce_extend_tz;
    use polars::prelude::*;

    fn dt_col(name: &str, vals: &[i64], tz: Option<&str>) -> Column {
        let ca = Int64Chunked::from_slice(name.into(), vals);
        let tz = tz.map(|t| unsafe { TimeZone::new_unchecked(t) });
        ca.into_datetime(TimeUnit::Nanoseconds, tz)
            .into_series()
            .into_column()
    }

    #[test]
    fn utc_incoming_relabelled_to_naive_target_and_extends() {
        let height = 2usize;
        let target = DataFrame::new(
            height,
            vec![
                Column::new("seq".into(), &[1i64, 2]),
                dt_col("ingest_ts", &[1_000, 2_000], None),
            ],
        )
        .unwrap();
        let incoming = DataFrame::new(
            height,
            vec![
                Column::new("seq".into(), &[3i64, 4]),
                dt_col("ingest_ts", &[3_000, 4_000], Some("UTC")),
            ],
        )
        .unwrap();

        let coerced = coerce_extend_tz(&target, &incoming);
        assert_eq!(
            coerced.column("ingest_ts").unwrap().dtype(),
            &DataType::Datetime(TimeUnit::Nanoseconds, None)
        );

        let mut t = target.clone();
        t.extend(&coerced).expect("extend after tz relabel");
        assert_eq!(t.height(), 4);
        let phys = t
            .column("ingest_ts")
            .unwrap()
            .as_materialized_series()
            .to_physical_repr()
            .into_owned();
        let got: Vec<i64> = phys.i64().unwrap().into_no_null_iter().collect();
        assert_eq!(got, vec![1_000, 2_000, 3_000, 4_000]);
    }

    #[test]
    fn naive_incoming_relabelled_to_utc_target_both_directions() {
        let height = 1usize;
        let target = DataFrame::new(
            height,
            vec![dt_col("ts", &[10_000], Some("UTC"))],
        )
        .unwrap();
        let incoming = DataFrame::new(height, vec![dt_col("ts", &[20_000], None)]).unwrap();
        let coerced = coerce_extend_tz(&target, &incoming);
        assert_eq!(
            coerced.column("ts").unwrap().dtype(),
            &DataType::Datetime(TimeUnit::Nanoseconds, Some(unsafe { TimeZone::new_unchecked("UTC") }))
        );
        let mut t = target.clone();
        t.extend(&coerced).expect("extend naive->UTC target");
        let phys = t
            .column("ts")
            .unwrap()
            .as_materialized_series()
            .to_physical_repr()
            .into_owned();
        let got: Vec<i64> = phys.i64().unwrap().into_no_null_iter().collect();
        assert_eq!(got, vec![10_000, 20_000]);
    }

    #[test]
    fn matching_tz_is_zero_touch_noop() {
        let height = 1usize;
        let target = DataFrame::new(height, vec![dt_col("ts", &[1i64], Some("UTC"))]).unwrap();
        let incoming = DataFrame::new(height, vec![dt_col("ts", &[2i64], Some("UTC"))]).unwrap();
        let coerced = coerce_extend_tz(&target, &incoming);
        assert_eq!(coerced.column("ts").unwrap().dtype(), incoming.column("ts").unwrap().dtype());
    }

    #[test]
    fn different_time_unit_is_left_untouched() {
        let height = 1usize;
        let target = DataFrame::new(height, vec![dt_col("ts", &[1i64], None)]).unwrap();
        let ms = Int64Chunked::from_slice("ts".into(), &[2i64])
            .into_datetime(TimeUnit::Milliseconds, Some(unsafe { TimeZone::new_unchecked("UTC") }))
            .into_series()
            .into_column();
        let incoming = DataFrame::new(height, vec![ms]).unwrap();
        let coerced = coerce_extend_tz(&target, &incoming);
        assert_eq!(
            coerced.column("ts").unwrap().dtype(),
            &DataType::Datetime(TimeUnit::Milliseconds, Some(unsafe { TimeZone::new_unchecked("UTC") }))
        );
    }
}

#[cfg(test)]
mod sequence_reader_tests {
    use super::count_seq_messages_on_reader;
    use std::io::{self, Read};

    struct ReadFailure;

    impl Read for ReadFailure {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("simulated disk error"))
        }
    }

    #[test]
    fn repair_propagates_header_and_payload_io_errors() {
        for decode in [false, true] {
            let result = count_seq_messages_on_reader(&mut ReadFailure, decode, false, Some(25));
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("simulated disk error")
            );
            let mut header = [0; 16];
            header[0] = 1;
            let mut reader = header.as_slice().chain(ReadFailure);
            let result = count_seq_messages_on_reader(&mut reader, decode, false, Some(25));
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("simulated disk error")
            );
        }
    }
}
