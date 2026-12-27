//! Pure-Rust DEFLATE (RFC 1951) compressor with LZ77 hash chains and dynamic Huffman
//! blocks, plus zlib (RFC 1950) and gzip (RFC 1952) container helpers.
//!
//! Zero external crates and zero `unsafe` code. Decompression reuses the inflater in
//! [`crate::image_codec`].

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::IoError;
use crate::image_codec::{adler32, crc32_update, inflate_raw};

const WINDOW: usize = 32_768;
const HASH_BITS: u32 = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
const NO_POS: usize = usize::MAX;
const MIN_MATCH: usize = 3;
const MAX_MATCH: usize = 258;
const MAX_CHAIN: usize = 48;
const NICE_MATCH: usize = 128;
const BLOCK_TOKENS: usize = 1 << 16;

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

#[derive(Debug, Clone, Copy)]
enum Token {
    Literal(u8),
    Match { len: u16, dist: u16 },
}

/// Compresses `data` into a raw DEFLATE bit stream (no container).
#[must_use]
pub fn deflate_raw(data: &[u8]) -> Vec<u8> {
    if data.is_empty() {
        // Single final stored block of length 0.
        return vec![0x01, 0x00, 0x00, 0xFF, 0xFF];
    }
    let tokens = lz77_tokens(data);
    let mut writer = BitWriter::with_capacity(data.len() / 3 + 64);
    let block_count = tokens.len().div_ceil(BLOCK_TOKENS).max(1);
    for (idx, block) in tokens.chunks(BLOCK_TOKENS).enumerate() {
        write_dynamic_block(&mut writer, block, idx + 1 == block_count);
    }
    writer.finish()
}

/// Compresses `data` into a zlib stream (`78 9C` header + DEFLATE + Adler-32).
#[must_use]
pub fn zlib_compress(data: &[u8]) -> Vec<u8> {
    let body = deflate_raw(data);
    let mut out = Vec::with_capacity(body.len() + 6);
    out.extend_from_slice(&[0x78, 0x9C]);
    out.extend_from_slice(&body);
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

/// Compresses `data` into a standard `.gz` stream (readable by gzip, 7-Zip, etc.).
#[must_use]
pub fn gzip_compress(data: &[u8]) -> Vec<u8> {
    let body = deflate_raw(data);
    let mut out = Vec::with_capacity(body.len() + 18);
    // ID1 ID2 CM FLG MTIME(4) XFL OS(255 = unknown)
    out.extend_from_slice(&[0x1F, 0x8B, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0xFF]);
    out.extend_from_slice(&body);
    out.extend_from_slice(&crc32(data).to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}

/// Returns `true` if `bytes` start with the gzip magic number.
#[must_use]
pub fn is_gzip(bytes: &[u8]) -> bool {
    bytes.len() >= 2 && bytes[0] == 0x1F && bytes[1] == 0x8B
}

/// Decompresses a gzip stream and verifies its CRC-32 and length trailer.
pub fn gzip_decompress(bytes: &[u8]) -> Result<Vec<u8>, IoError> {
    if bytes.len() < 18 || !is_gzip(bytes) || bytes[2] != 0x08 {
        return Err(gz_err("invalid gzip header"));
    }
    let flags = bytes[3];
    let mut pos = 10usize;
    if flags & 0x04 != 0 {
        let xlen = usize::from(u16::from_le_bytes([
            *bytes.get(pos).ok_or_else(|| gz_err("truncated gzip FEXTRA"))?,
            *bytes.get(pos + 1).ok_or_else(|| gz_err("truncated gzip FEXTRA"))?,
        ]));
        pos += 2 + xlen;
    }
    for flag in [0x08u8, 0x10] {
        if flags & flag != 0 {
            while *bytes.get(pos).ok_or_else(|| gz_err("truncated gzip header string"))? != 0 {
                pos += 1;
            }
            pos += 1;
        }
    }
    if flags & 0x02 != 0 {
        pos += 2;
    }
    if pos + 8 > bytes.len() {
        return Err(gz_err("truncated gzip stream"));
    }

    let out = inflate_raw(&bytes[pos..bytes.len() - 8])?;
    let trailer = &bytes[bytes.len() - 8..];
    let expected_crc = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    let expected_len = u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);
    if crc32(&out) != expected_crc || (out.len() as u32) != expected_len {
        return Err(gz_err("gzip checksum mismatch (file corrupted)"));
    }
    Ok(out)
}

fn crc32(data: &[u8]) -> u32 {
    crc32_update(0xFFFF_FFFF, data) ^ 0xFFFF_FFFF
}

fn gz_err(message: &str) -> IoError {
    IoError::Parse {
        format: "GZIP",
        line: None,
        message: message.to_string(),
    }
}

/// Returns `true` if `bytes` start with a ZIP local file header (`PK\x03\x04`).
#[must_use]
pub fn is_zip(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[..4] == b"PK\x03\x04"
}

/// Wraps a single file entry in a standard ZIP archive (DEFLATE method 8).
///
/// The resulting archive can be opened directly by Windows Explorer, macOS Finder,
/// `unzip`, 7-Zip, etc.
#[must_use]
pub fn zip_single_file(entry_name: &str, data: &[u8]) -> Vec<u8> {
    let name_bytes = entry_name.as_bytes();
    let name_len = name_bytes.len() as u16;
    let body = deflate_raw(data);
    let crc = crc32(data);
    let comp_len = body.len() as u32;
    let uncomp_len = data.len() as u32;

    let cd_offset = (30 + name_bytes.len() + body.len()) as u32;
    let cd_size = (46 + name_bytes.len()) as u32;

    let mut out = Vec::with_capacity(cd_offset as usize + cd_size as usize + 22);

    // Local File Header
    out.extend_from_slice(b"PK\x03\x04");
    out.extend_from_slice(&20u16.to_le_bytes()); // version needed (2.0)
    out.extend_from_slice(&0u16.to_le_bytes()); // flags
    out.extend_from_slice(&8u16.to_le_bytes()); // compression method (DEFLATE)
    out.extend_from_slice(&0u16.to_le_bytes()); // mod time
    out.extend_from_slice(&0x0021u16.to_le_bytes()); // mod date (1980-01-01)
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&comp_len.to_le_bytes());
    out.extend_from_slice(&uncomp_len.to_le_bytes());
    out.extend_from_slice(&name_len.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // extra len
    out.extend_from_slice(name_bytes);
    out.extend_from_slice(&body);

    // Central Directory File Header
    out.extend_from_slice(b"PK\x01\x02");
    out.extend_from_slice(&20u16.to_le_bytes()); // version made by
    out.extend_from_slice(&20u16.to_le_bytes()); // version needed
    out.extend_from_slice(&0u16.to_le_bytes()); // flags
    out.extend_from_slice(&8u16.to_le_bytes()); // compression method (DEFLATE)
    out.extend_from_slice(&0u16.to_le_bytes()); // mod time
    out.extend_from_slice(&0x0021u16.to_le_bytes()); // mod date
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&comp_len.to_le_bytes());
    out.extend_from_slice(&uncomp_len.to_le_bytes());
    out.extend_from_slice(&name_len.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // extra len
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len
    out.extend_from_slice(&0u16.to_le_bytes()); // disk number start
    out.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
    out.extend_from_slice(&0u32.to_le_bytes()); // external attrs
    out.extend_from_slice(&0u32.to_le_bytes()); // local header offset
    out.extend_from_slice(name_bytes);

    // End of Central Directory Record
    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&0u16.to_le_bytes()); // disk number
    out.extend_from_slice(&0u16.to_le_bytes()); // cd start disk
    out.extend_from_slice(&1u16.to_le_bytes()); // entries on disk
    out.extend_from_slice(&1u16.to_le_bytes()); // total entries
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len
    out
}

/// Extracts the first file entry from a ZIP archive (supports stored and DEFLATE entries)
/// and verifies its CRC-32 checksum and uncompressed size.
pub fn unzip_first_file(bytes: &[u8]) -> Result<Vec<u8>, IoError> {
    if !is_zip(bytes) || bytes.len() < 30 {
        return Err(zip_err("invalid ZIP header"));
    }

    // Prefer the Central Directory (handles archives written with data descriptors).
    let (method, expected_crc, comp_len, expected_len, local_off) = read_first_cd_entry(bytes)
        .unwrap_or_else(|| {
            (
                read_u16(bytes, 8),
                read_u32(bytes, 14),
                read_u32(bytes, 18) as usize,
                read_u32(bytes, 22),
                0usize,
            )
        });

    let lh = bytes
        .get(local_off..local_off + 30)
        .ok_or_else(|| zip_err("truncated ZIP local header"))?;
    if &lh[..4] != b"PK\x03\x04" {
        return Err(zip_err("invalid ZIP local header signature"));
    }
    let name_len = usize::from(read_u16(lh, 26));
    let extra_len = usize::from(read_u16(lh, 28));
    let data_start = local_off + 30 + name_len + extra_len;
    let data_end = data_start
        .checked_add(comp_len)
        .ok_or_else(|| zip_err("ZIP entry length overflow"))?;
    let payload = bytes
        .get(data_start..data_end)
        .ok_or_else(|| zip_err("truncated ZIP entry payload"))?;

    let out = match method {
        0 => payload.to_vec(),
        8 => inflate_raw(payload)?,
        other => return Err(zip_err(&format!("unsupported ZIP compression method {other}"))),
    };

    if crc32(&out) != expected_crc || (out.len() as u32) != expected_len {
        return Err(zip_err("ZIP checksum mismatch (file corrupted)"));
    }
    Ok(out)
}

/// Extracts all file entries `(path, bytes)` from a ZIP archive (supports Stored and DEFLATE,
/// including archives written with data descriptors such as `.3mf` CAD exports).
pub fn unzip_all_entries(bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>, IoError> {
    if !is_zip(bytes) || bytes.len() < 22 {
        return Err(zip_err("invalid ZIP header"));
    }
    let entries = read_all_cd_entries(bytes)
        .ok_or_else(|| zip_err("missing or invalid ZIP central directory"))?;
    let mut result = Vec::with_capacity(entries.len());
    for entry in entries {
        if entry.name.ends_with('/') {
            continue;
        }
        let lh = bytes
            .get(entry.local_off..entry.local_off + 30)
            .ok_or_else(|| zip_err("truncated ZIP local header"))?;
        if &lh[..4] != b"PK\x03\x04" {
            return Err(zip_err("invalid ZIP local header signature"));
        }
        let name_len = usize::from(read_u16(lh, 26));
        let extra_len = usize::from(read_u16(lh, 28));
        let data_start = entry.local_off + 30 + name_len + extra_len;
        let data_end = data_start
            .checked_add(entry.comp_len)
            .ok_or_else(|| zip_err("ZIP entry length overflow"))?;
        let payload = bytes
            .get(data_start..data_end)
            .ok_or_else(|| zip_err("truncated ZIP entry payload"))?;
        let out = match entry.method {
            0 => payload.to_vec(),
            8 => inflate_raw(payload)?,
            other => {
                return Err(zip_err(&format!(
                    "unsupported ZIP compression method {other}"
                )));
            }
        };
        if crc32(&out) != entry.expected_crc || (out.len() as u32) != entry.expected_len {
            return Err(zip_err("ZIP checksum mismatch (file corrupted)"));
        }
        result.push((entry.name, out));
    }
    Ok(result)
}

struct ZipCdEntry {
    name: String,
    method: u16,
    expected_crc: u32,
    comp_len: usize,
    expected_len: u32,
    local_off: usize,
}

fn read_all_cd_entries(bytes: &[u8]) -> Option<Vec<ZipCdEntry>> {
    if bytes.len() < 22 {
        return None;
    }
    let search_start = bytes.len().saturating_sub(22 + 65_535);
    let mut eocd_pos = None;
    for i in (search_start..=bytes.len() - 22).rev() {
        if &bytes[i..i + 4] == b"PK\x05\x06" {
            eocd_pos = Some(i);
            break;
        }
    }
    let eocd = eocd_pos?;
    let total_entries = usize::from(read_u16(bytes, eocd + 10));
    let mut pos = read_u32(bytes, eocd + 16) as usize;
    let mut out = Vec::with_capacity(total_entries);
    for _ in 0..total_entries {
        let cd = bytes.get(pos..pos + 46)?;
        if &cd[..4] != b"PK\x01\x02" {
            return None;
        }
        let method = read_u16(cd, 10);
        let expected_crc = read_u32(cd, 16);
        let comp_len = read_u32(cd, 20) as usize;
        let expected_len = read_u32(cd, 24);
        let name_len = usize::from(read_u16(cd, 28));
        let extra_len = usize::from(read_u16(cd, 30));
        let comment_len = usize::from(read_u16(cd, 32));
        let local_off = read_u32(cd, 42) as usize;
        let name_bytes = bytes.get(pos + 46..pos + 46 + name_len)?;
        let name = String::from_utf8_lossy(name_bytes).into_owned();
        out.push(ZipCdEntry {
            name,
            method,
            expected_crc,
            comp_len,
            expected_len,
            local_off,
        });
        pos = pos
            .checked_add(46 + name_len + extra_len + comment_len)?;
    }
    Some(out)
}

fn read_first_cd_entry(bytes: &[u8]) -> Option<(u16, u32, usize, u32, usize)> {
    let first = read_all_cd_entries(bytes)?.into_iter().next()?;
    Some((
        first.method,
        first.expected_crc,
        first.comp_len,
        first.expected_len,
        first.local_off,
    ))
}

fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn zip_err(message: &str) -> IoError {
    IoError::Parse {
        format: "ZIP",
        line: None,
        message: message.to_string(),
    }
}


// ---------------------------------------------------------------------------
// LZ77 match finder (hash chains over a 32 KiB sliding window)
// ---------------------------------------------------------------------------

fn hash3(data: &[u8], i: usize) -> usize {
    let v = (u32::from(data[i]) << 16) | (u32::from(data[i + 1]) << 8) | u32::from(data[i + 2]);
    (v.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize
}

fn lz77_tokens(data: &[u8]) -> Vec<Token> {
    let n = data.len();
    let mut tokens = Vec::with_capacity(n / 3 + 16);
    let mut head = vec![NO_POS; HASH_SIZE];
    let mut prev = vec![NO_POS; WINDOW];

    let mut i = 0usize;
    while i < n {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;

        if i + MIN_MATCH <= n {
            let h = hash3(data, i);
            let max_len = (n - i).min(MAX_MATCH);
            let mut cand = head[h];
            let mut chain = 0usize;
            while cand != NO_POS && cand < i && chain < MAX_CHAIN {
                let dist = i - cand;
                if dist > WINDOW {
                    break;
                }
                if data[cand + best_len.min(max_len - 1)] == data[i + best_len.min(max_len - 1)] {
                    let mut len = 0usize;
                    while len < max_len && data[cand + len] == data[i + len] {
                        len += 1;
                    }
                    if len > best_len {
                        best_len = len;
                        best_dist = dist;
                        if len >= NICE_MATCH.min(max_len) {
                            break;
                        }
                    }
                }
                let next = prev[cand % WINDOW];
                if next == NO_POS || next >= cand {
                    break;
                }
                cand = next;
                chain += 1;
            }
            prev[i % WINDOW] = head[h];
            head[h] = i;
        }

        if best_len >= MIN_MATCH {
            tokens.push(Token::Match {
                len: best_len as u16,
                dist: best_dist as u16,
            });
            for j in (i + 1)..(i + best_len) {
                if j + MIN_MATCH <= n {
                    let h = hash3(data, j);
                    prev[j % WINDOW] = head[h];
                    head[h] = j;
                }
            }
            i += best_len;
        } else {
            tokens.push(Token::Literal(data[i]));
            i += 1;
        }
    }
    tokens
}

// ---------------------------------------------------------------------------
// Dynamic Huffman block writer
// ---------------------------------------------------------------------------

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    count: u32,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            buf: 0,
            count: 0,
        }
    }

    fn write(&mut self, value: u32, bits: u32) {
        if bits == 0 {
            return;
        }
        let masked = u64::from(value) & ((1u64 << bits) - 1);
        self.buf |= masked << self.count;
        self.count += bits;
        while self.count >= 8 {
            self.out.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.count -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.count > 0 {
            self.out.push((self.buf & 0xFF) as u8);
        }
        self.out
    }
}

fn length_symbol(len: u16) -> (usize, u32, u32) {
    let idx = LEN_BASE.iter().rposition(|&base| base <= len).unwrap_or(0);
    (
        idx,
        u32::from(len - LEN_BASE[idx]),
        u32::from(LEN_EXTRA[idx]),
    )
}

fn distance_symbol(dist: u16) -> (usize, u32, u32) {
    let idx = DIST_BASE.iter().rposition(|&base| base <= dist).unwrap_or(0);
    (
        idx,
        u32::from(dist - DIST_BASE[idx]),
        u32::from(DIST_EXTRA[idx]),
    )
}

fn write_dynamic_block(w: &mut BitWriter, tokens: &[Token], is_final: bool) {
    let mut lit_freq = [0u32; 286];
    let mut dist_freq = [0u32; 30];
    for token in tokens {
        match *token {
            Token::Literal(b) => lit_freq[usize::from(b)] += 1,
            Token::Match { len, dist } => {
                lit_freq[257 + length_symbol(len).0] += 1;
                dist_freq[distance_symbol(dist).0] += 1;
            }
        }
    }
    lit_freq[256] += 1;
    ensure_two_symbols(&mut lit_freq);
    ensure_two_symbols(&mut dist_freq);

    let lit_lens = huffman_lengths(&lit_freq, 15);
    let dist_lens = huffman_lengths(&dist_freq, 15);
    let hlit = last_used(&lit_lens).max(256) + 1;
    let hdist = last_used(&dist_lens) + 1;

    let mut all_lens = Vec::with_capacity(hlit + hdist);
    all_lens.extend_from_slice(&lit_lens[..hlit]);
    all_lens.extend_from_slice(&dist_lens[..hdist]);
    let cl_syms = rle_code_lengths(&all_lens);

    let mut cl_freq = [0u32; 19];
    for &(sym, _) in &cl_syms {
        cl_freq[usize::from(sym)] += 1;
    }
    ensure_two_symbols(&mut cl_freq);
    let cl_lens = huffman_lengths(&cl_freq, 7);
    let cl_codes = canonical_codes(&cl_lens);
    let mut hclen = 19usize;
    while hclen > 4 && cl_lens[CL_ORDER[hclen - 1]] == 0 {
        hclen -= 1;
    }

    w.write(u32::from(is_final), 1);
    w.write(2, 2);
    w.write((hlit - 257) as u32, 5);
    w.write((hdist - 1) as u32, 5);
    w.write((hclen - 4) as u32, 4);
    for &idx in &CL_ORDER[..hclen] {
        w.write(u32::from(cl_lens[idx]), 3);
    }
    for &(sym, extra) in &cl_syms {
        let s = usize::from(sym);
        w.write(u32::from(cl_codes[s]), u32::from(cl_lens[s]));
        match sym {
            16 => w.write(u32::from(extra), 2),
            17 => w.write(u32::from(extra), 3),
            18 => w.write(u32::from(extra), 7),
            _ => {}
        }
    }

    let lit_codes = canonical_codes(&lit_lens);
    let dist_codes = canonical_codes(&dist_lens);
    for token in tokens {
        match *token {
            Token::Literal(b) => {
                let s = usize::from(b);
                w.write(u32::from(lit_codes[s]), u32::from(lit_lens[s]));
            }
            Token::Match { len, dist } => {
                let (lsym, lextra, lbits) = length_symbol(len);
                let ls = 257 + lsym;
                w.write(u32::from(lit_codes[ls]), u32::from(lit_lens[ls]));
                w.write(lextra, lbits);
                let (dsym, dextra, dbits) = distance_symbol(dist);
                w.write(u32::from(dist_codes[dsym]), u32::from(dist_lens[dsym]));
                w.write(dextra, dbits);
            }
        }
    }
    w.write(u32::from(lit_codes[256]), u32::from(lit_lens[256]));
}

fn last_used(lens: &[u8]) -> usize {
    lens.iter().rposition(|&l| l > 0).unwrap_or(0)
}

/// DEFLATE decoders expect complete prefix codes; guarantee at least two used symbols.
fn ensure_two_symbols(freqs: &mut [u32]) {
    let mut used = freqs.iter().filter(|&&f| f > 0).count();
    for f in freqs.iter_mut() {
        if used >= 2 {
            break;
        }
        if *f == 0 {
            *f = 1;
            used += 1;
        }
    }
}

/// Run-length encodes the concatenated code lengths with symbols 16 (repeat previous),
/// 17 (3-10 zeros), and 18 (11-138 zeros). Returns `(symbol, extra_bits_value)`.
fn rle_code_lengths(lens: &[u8]) -> Vec<(u8, u8)> {
    let mut out = Vec::with_capacity(lens.len());
    let mut i = 0usize;
    while i < lens.len() {
        let l = lens[i];
        let mut run = 1usize;
        while i + run < lens.len() && lens[i + run] == l {
            run += 1;
        }
        if l == 0 {
            let mut r = run;
            while r >= 11 {
                let c = r.min(138);
                out.push((18, (c - 11) as u8));
                r -= c;
            }
            if r >= 3 {
                out.push((17, (r - 3) as u8));
                r = 0;
            }
            out.extend(std::iter::repeat_n((0u8, 0u8), r));
        } else {
            out.push((l, 0));
            let mut r = run - 1;
            while r >= 3 {
                let c = r.min(6);
                out.push((16, (c - 3) as u8));
                r -= c;
            }
            out.extend(std::iter::repeat_n((l, 0u8), r));
        }
        i += run;
    }
    out
}

/// Builds Huffman code lengths limited to `max_bits` by repeatedly flattening
/// the frequency distribution until the optimal tree fits.
fn huffman_lengths(freqs: &[u32], max_bits: u8) -> Vec<u8> {
    let mut f = freqs.to_vec();
    loop {
        let lens = build_huffman_lengths(&f);
        if lens.iter().all(|&l| l <= max_bits) {
            return lens;
        }
        for x in &mut f {
            if *x > 0 {
                *x = (*x >> 1).max(1);
            }
        }
    }
}

fn build_huffman_lengths(freqs: &[u32]) -> Vec<u8> {
    let mut lens = vec![0u8; freqs.len()];
    let used: Vec<usize> = (0..freqs.len()).filter(|&s| freqs[s] > 0).collect();
    match used.len() {
        0 => return lens,
        1 => {
            lens[used[0]] = 1;
            return lens;
        }
        _ => {}
    }

    let mut parent: Vec<usize> = vec![NO_POS; used.len()];
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = used
        .iter()
        .enumerate()
        .map(|(k, &s)| Reverse((u64::from(freqs[s]), k)))
        .collect();
    while heap.len() > 1 {
        let (Some(Reverse((wa, a))), Some(Reverse((wb, b)))) = (heap.pop(), heap.pop()) else {
            break;
        };
        let id = parent.len();
        parent.push(NO_POS);
        parent[a] = id;
        parent[b] = id;
        heap.push(Reverse((wa + wb, id)));
    }

    for (k, &sym) in used.iter().enumerate() {
        let mut depth = 0u32;
        let mut node = k;
        while parent[node] != NO_POS {
            node = parent[node];
            depth += 1;
        }
        lens[sym] = depth.min(255) as u8;
    }
    lens
}

/// Canonical Huffman codes, bit-reversed for LSB-first DEFLATE output.
fn canonical_codes(lens: &[u8]) -> Vec<u16> {
    let mut bl_count = [0u32; 16];
    for &l in lens {
        if l > 0 {
            bl_count[usize::from(l)] += 1;
        }
    }
    let mut next_code = [0u32; 16];
    let mut code = 0u32;
    for bits in 1..16 {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    lens.iter()
        .map(|&l| {
            if l == 0 {
                0
            } else {
                let c = next_code[usize::from(l)];
                next_code[usize::from(l)] += 1;
                reverse_bits(c, l)
            }
        })
        .collect()
}

fn reverse_bits(code: u32, len: u8) -> u16 {
    let mut result = 0u32;
    let mut c = code;
    for _ in 0..len {
        result = (result << 1) | (c & 1);
        c >>= 1;
    }
    result as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write as _;

    fn sample_inputs() -> Vec<Vec<u8>> {
        let mut text = String::new();
        for i in 0..4000 {
            let _ = writeln!(text, "V {:.9} {:.9} {:.9}", f64::from(i) * 0.37, -1.5, 12.25);
        }
        let mut pseudo_random = Vec::with_capacity(50_000);
        let mut state = 0x1234_5678u32;
        for _ in 0..50_000 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            pseudo_random.push((state >> 24) as u8);
        }
        vec![
            Vec::new(),
            b"a".to_vec(),
            b"ab".to_vec(),
            vec![0u8; 300_000],
            b"abcabcabcabcabcabcabcabcabcabcabcabc".to_vec(),
            text.into_bytes(),
            pseudo_random,
        ]
    }

    #[test]
    fn deflate_zlib_and_gzip_round_trip_bit_exact() {
        for input in sample_inputs() {
            let raw = deflate_raw(&input);
            assert_eq!(inflate_raw(&raw).expect("inflate raw"), input);

            let gz = gzip_compress(&input);
            assert!(is_gzip(&gz));
            assert_eq!(gzip_decompress(&gz).expect("gunzip"), input);

            let z = zlib_compress(&input);
            assert_eq!(z[0], 0x78);
            assert_eq!(inflate_raw(&z[2..z.len() - 4]).expect("inflate zlib body"), input);
        }
    }

    #[test]
    fn compresses_project_like_text_substantially() {
        let mut text = String::new();
        for i in 0..5000 {
            let _ = writeln!(text,
                "F {} {} {} 0 1 {:.7} {:.7} {:.7} {:.7} {:.7} {:.7}",
                i,
                i + 1,
                i + 2,
                0.25,
                0.5,
                0.75,
                f64::from(i % 97) / 97.0,
                0.125,
                0.875
            );
        }
        let gz = gzip_compress(text.as_bytes());
        assert!(
            gz.len() * 4 < text.len(),
            "expected >4x compression, got {} -> {}",
            text.len(),
            gz.len()
        );
    }

    #[test]
    fn corrupted_gzip_is_rejected() {
        let mut gz = gzip_compress(b"FoldCraft project data FoldCraft project data");
        let last = gz.len() - 5;
        gz[last] ^= 0xFF;
        assert!(gzip_decompress(&gz).is_err());
    }

    #[test]
    fn zip_round_trips_and_rejects_corrupted_data() {
        let data = b"FOLDCRAFT_PROJECT 1
NAME Testmodell
".repeat(40);
        let zip = zip_single_file("project.foldcraft", &data);
        assert!(is_zip(&zip));
        assert!(zip.len() * 4 < data.len());
        let extracted = unzip_first_file(&zip).expect("unzip");
        assert_eq!(extracted, data);

        let mut bad = zip;
        let mid = bad.len() / 2;
        bad[mid] ^= 0xFF;
        assert!(unzip_first_file(&bad).is_err());
    }
}
