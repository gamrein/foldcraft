//! Pure-Rust image decoder/encoder (PNG with RFC 1951 DEFLATE, BMP, PPM) and Base64 helpers.
//!
//! Zero external crates and zero `unsafe` code.

use std::fs;
use std::path::Path;

use foldcraft_core::TextureImage;

use crate::IoError;

/// Decodes a PNG, BMP, or PPM image file from disk into an RGBA8 `TextureImage`.
pub fn decode_image_file(path: &Path) -> Result<TextureImage, IoError> {
    let bytes = fs::read(path)?;
    decode_image_bytes(&bytes)
}

/// Auto-detects and decodes PNG, BMP, or binary PPM (`P6`) bytes into an RGBA8 `TextureImage`.
pub fn decode_image_bytes(bytes: &[u8]) -> Result<TextureImage, IoError> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        decode_png(bytes)
    } else if bytes.starts_with(b"BM") {
        decode_bmp(bytes)
    } else if bytes.starts_with(b"P6") {
        decode_ppm(bytes)
    } else {
        Err(IoError::Parse {
            format: "IMAGE",
            line: None,
            message: "unsupported image format (supported: PNG, BMP, PPM)".to_string(),
        })
    }
}

/// Encodes an RGBA8 `TextureImage` as a valid standard PNG byte stream (RGBA).
///
/// Uses adaptive per-scanline filtering (None/Sub/Up/Average/Paeth, minimum
/// sum of absolute differences heuristic) followed by DEFLATE compression.
#[must_use]
pub fn encode_png(image: &TextureImage) -> Vec<u8> {
    let w = image.width;
    let h = image.height;
    let raw = filter_scanlines(&image.rgba, w as usize * 4, h as usize);
    let zlib = crate::deflate::zlib_compress(&raw);

    let mut out = Vec::with_capacity(64 + zlib.len());
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(6); // color type RGBA
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    write_png_chunk(&mut out, *b"IHDR", &ihdr);
    write_png_chunk(&mut out, *b"IDAT", &zlib);
    write_png_chunk(&mut out, *b"IEND", &[]);
    out
}

/// Applies the PNG filter (0..=4) with the smallest absolute-difference sum to each row.
fn filter_scanlines(rgba: &[u8], row_bytes: usize, height: usize) -> Vec<u8> {
    const BPP: usize = 4;
    let mut raw = Vec::with_capacity((row_bytes + 1) * height);
    let zero_row = vec![0u8; row_bytes];
    let mut candidate = vec![0u8; row_bytes];
    let mut best = vec![0u8; row_bytes];
    for y in 0..height {
        let start = y * row_bytes;
        let Some(cur) = rgba.get(start..start + row_bytes) else {
            break;
        };
        let prev = if y == 0 {
            zero_row.as_slice()
        } else {
            &rgba[start - row_bytes..start]
        };
        let mut best_filter = 0u8;
        let mut best_score = u64::MAX;
        for filter in 0..=4u8 {
            let mut score = 0u64;
            for i in 0..row_bytes {
                let a = if i >= BPP { cur[i - BPP] } else { 0 };
                let b = prev[i];
                let c = if i >= BPP { prev[i - BPP] } else { 0 };
                let predictor = match filter {
                    0 => 0,
                    1 => a,
                    2 => b,
                    3 => u16::midpoint(u16::from(a), u16::from(b)) as u8,
                    _ => paeth_predictor(a, b, c),
                };
                let value = cur[i].wrapping_sub(predictor);
                candidate[i] = value;
                score += u64::from(value.cast_signed().unsigned_abs());
            }
            if score < best_score {
                best_score = score;
                best_filter = filter;
                std::mem::swap(&mut best, &mut candidate);
            }
        }
        raw.push(best_filter);
        raw.extend_from_slice(&best);
    }
    raw
}

fn write_png_chunk(out: &mut Vec<u8>, tag: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&tag);
    out.extend_from_slice(data);
    let mut crc = crc32_update(0xFFFF_FFFF, &tag);
    crc = crc32_update(crc, data) ^ 0xFFFF_FFFF;
    out.extend_from_slice(&crc.to_be_bytes());
}

pub(crate) fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    crc
}

pub(crate) fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a = (a + u32::from(byte)) % MOD;
        b = (b + a) % MOD;
    }
    (b << 16) | a
}

// ---------------------------------------------------------------------------
// PNG decoder (8-bit Grayscale / RGB / Indexed / Gray+Alpha / RGBA, non-interlaced)
// ---------------------------------------------------------------------------

fn png_err(msg: impl Into<String>) -> IoError {
    IoError::Parse {
        format: "PNG",
        line: None,
        message: msg.into(),
    }
}

fn decode_png(bytes: &[u8]) -> Result<TextureImage, IoError> {
    if bytes.len() < 33 || !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Err(png_err("invalid PNG signature"));
    }

    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut color_type = 0u8;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();
    let mut saw_ihdr = false;

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([
            bytes[pos],
            bytes[pos + 1],
            bytes[pos + 2],
            bytes[pos + 3],
        ]) as usize;
        let tag = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| png_err("chunk length overflow"))?;
        if data_end + 4 > bytes.len() {
            return Err(png_err("truncated PNG chunk"));
        }
        let chunk = &bytes[data_start..data_end];
        pos = data_end + 4;

        match tag {
            b"IHDR" => {
                if chunk.len() != 13 {
                    return Err(png_err("invalid IHDR chunk length"));
                }
                width = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                height = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                let bit_depth = chunk[8];
                color_type = chunk[9];
                let interlace = chunk[12];
                if width == 0 || height == 0 || width > 8192 || height > 8192 {
                    return Err(png_err("invalid PNG dimensions"));
                }
                if bit_depth != 8 {
                    return Err(png_err(format!("unsupported PNG bit depth {bit_depth} (expected 8)")));
                }
                if interlace != 0 {
                    return Err(png_err("interlaced PNG images are not supported"));
                }
                saw_ihdr = true;
            }
            b"PLTE" => {
                for rgb in chunk.as_chunks::<3>().0 {
                    palette.push(*rgb);
                }
            }
            b"tRNS" => {
                trns.extend_from_slice(chunk);
            }
            b"IDAT" => {
                idat.extend_from_slice(chunk);
            }
            b"IEND" => break,
            _ => {}
        }
    }

    if !saw_ihdr || idat.is_empty() {
        return Err(png_err("missing IHDR or IDAT chunk"));
    }

    let bpp: usize = match color_type {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        other => return Err(png_err(format!("unsupported PNG color type {other}"))),
    };

    let inflated = zlib_inflate(&idat)?;
    let row_bytes = (width as usize) * bpp;
    let stride = row_bytes + 1;
    let expected = stride * (height as usize);
    if inflated.len() < expected {
        return Err(png_err("decompressed PNG data shorter than expected"));
    }

    let mut prev_row = vec![0u8; row_bytes];
    let mut cur_row = vec![0u8; row_bytes];
    let mut rgba = Vec::with_capacity((width as usize) * (height as usize) * 4);

    for y in 0..height as usize {
        let filter = inflated[y * stride];
        let src = &inflated[y * stride + 1..y * stride + 1 + row_bytes];
        unfilter_scanline(filter, src, &prev_row, &mut cur_row, bpp)?;
        expand_scanline_to_rgba(color_type, &cur_row, &palette, &trns, &mut rgba)?;
        prev_row.copy_from_slice(&cur_row);
    }

    TextureImage::new(width, height, rgba).ok_or_else(|| png_err("failed to build TextureImage"))
}

fn unfilter_scanline(
    filter: u8,
    src: &[u8],
    prev: &[u8],
    out: &mut [u8],
    bpp: usize,
) -> Result<(), IoError> {
    for i in 0..src.len() {
        let x = src[i];
        let a = if i >= bpp { out[i - bpp] } else { 0 };
        let b = prev[i];
        let c = if i >= bpp { prev[i - bpp] } else { 0 };
        out[i] = match filter {
            0 => x,
            1 => x.wrapping_add(a),
            2 => x.wrapping_add(b),
            3 => x.wrapping_add(u16::midpoint(u16::from(a), u16::from(b)) as u8),
            4 => x.wrapping_add(paeth_predictor(a, b, c)),
            other => return Err(png_err(format!("invalid PNG filter byte {other}"))),
        };
    }
    Ok(())
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let ai = i32::from(a);
    let bi = i32::from(b);
    let ci = i32::from(c);
    let p = ai + bi - ci;
    let pa = (p - ai).abs();
    let pb = (p - bi).abs();
    let pc = (p - ci).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn expand_scanline_to_rgba(
    color_type: u8,
    row: &[u8],
    palette: &[[u8; 3]],
    trns: &[u8],
    rgba: &mut Vec<u8>,
) -> Result<(), IoError> {
    match color_type {
        0 => {
            for &g in row {
                rgba.extend_from_slice(&[g, g, g, 255]);
            }
        }
        2 => {
            for px in row.as_chunks::<3>().0 {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        3 => {
            for &idx in row {
                let rgb = palette
                    .get(usize::from(idx))
                    .copied()
                    .ok_or_else(|| png_err("palette index out of bounds"))?;
                let alpha = trns.get(usize::from(idx)).copied().unwrap_or(255);
                rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], alpha]);
            }
        }
        4 => {
            for px in row.as_chunks::<2>().0 {
                rgba.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
        }
        6 => {
            rgba.extend_from_slice(row);
        }
        _ => return Err(png_err("unsupported color type")),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Minimal RFC 1951 DEFLATE / zlib decompressor (pure safe Rust)
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u32,
    bit_count: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn ensure_bits(&mut self, n: u8) -> Result<(), IoError> {
        while self.bit_count < n {
            if self.byte_pos >= self.data.len() {
                return Err(png_err("unexpected EOF in DEFLATE stream"));
            }
            self.bit_buf |= u32::from(self.data[self.byte_pos]) << self.bit_count;
            self.byte_pos += 1;
            self.bit_count += 8;
        }
        Ok(())
    }

    fn read_bits(&mut self, n: u8) -> Result<u32, IoError> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure_bits(n)?;
        let val = self.bit_buf & ((1u32 << n) - 1);
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bit_count % 8;
        self.bit_buf >>= drop;
        self.bit_count -= drop;
    }

    fn read_u16_le(&mut self) -> Result<u16, IoError> {
        let lo = self.read_bits(8)?;
        let hi = self.read_bits(8)?;
        Ok((lo | (hi << 8)) as u16)
    }

    fn read_exact_bytes(&mut self, count: usize, out: &mut Vec<u8>) -> Result<(), IoError> {
        self.align_byte();
        let mut remaining = count;
        while remaining > 0 && self.bit_count >= 8 {
            out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_count -= 8;
            remaining -= 1;
        }
        if self.byte_pos + remaining > self.data.len() {
            return Err(png_err("truncated DEFLATE stored block"));
        }
        out.extend_from_slice(&self.data[self.byte_pos..self.byte_pos + remaining]);
        self.byte_pos += remaining;
        Ok(())
    }
}

struct HuffmanTree {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffmanTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self, IoError> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if usize::from(len) >= counts.len() {
                return Err(png_err("Huffman code length > 15"));
            }
            if len > 0 {
                counts[usize::from(len)] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..16 {
            offsets[bits] = total;
            total = total.saturating_add(counts[bits]);
        }
        let mut symbols = vec![0u16; usize::from(total)];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = usize::from(offsets[usize::from(len)]);
                if idx >= symbols.len() {
                    return Err(png_err("Huffman table overflow"));
                }
                symbols[idx] = sym as u16;
                offsets[usize::from(len)] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, IoError> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..16 {
            code |= reader.read_bits(1)?.cast_signed();
            let count = i32::from(self.counts[len]);
            if code - count < first {
                let sym_idx = index + (code - first) as usize;
                return self
                    .symbols
                    .get(sym_idx)
                    .copied()
                    .ok_or_else(|| png_err("invalid Huffman code"));
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(png_err("unrecognized Huffman symbol"))
    }
}

fn zlib_inflate(data: &[u8]) -> Result<Vec<u8>, IoError> {
    if data.len() < 6 {
        return Err(png_err("zlib stream too short"));
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 || ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return Err(png_err("invalid zlib header"));
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    inflate_raw(&data[start..])
}

/// Decodes a raw RFC 1951 DEFLATE bit stream (no zlib/gzip framing).
pub(crate) fn inflate_raw(data: &[u8]) -> Result<Vec<u8>, IoError> {
    let mut reader = BitReader::new(data);
    let mut out = Vec::new();

    loop {
        let bfinal = reader.read_bits(1)?;
        let btype = reader.read_bits(2)?;
        match btype {
            0 => {
                reader.align_byte();
                let len = reader.read_u16_le()?;
                let nlen = reader.read_u16_le()?;
                if len != !nlen {
                    return Err(png_err("corrupt DEFLATE stored block length"));
                }
                reader.read_exact_bytes(usize::from(len), &mut out)?;
            }
            1 => {
                let (lit_tree, dist_tree) = fixed_huffman_trees()?;
                inflate_huffman_block(&mut reader, &lit_tree, &dist_tree, &mut out)?;
            }
            2 => {
                let (lit_tree, dist_tree) = read_dynamic_huffman_trees(&mut reader)?;
                inflate_huffman_block(&mut reader, &lit_tree, &dist_tree, &mut out)?;
            }
            _ => return Err(png_err("invalid DEFLATE block type 3")),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

fn fixed_huffman_trees() -> Result<(HuffmanTree, HuffmanTree), IoError> {
    let mut lit = [0u8; 288];
    lit[..144].fill(8);
    lit[144..256].fill(9);
    lit[256..280].fill(7);
    lit[280..288].fill(8);
    let dist = [5u8; 32];
    Ok((
        HuffmanTree::from_lengths(&lit)?,
        HuffmanTree::from_lengths(&dist)?,
    ))
}

fn read_dynamic_huffman_trees(
    reader: &mut BitReader<'_>,
) -> Result<(HuffmanTree, HuffmanTree), IoError> {
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let hlit = reader.read_bits(5)? as usize + 257;
    let hdist = reader.read_bits(5)? as usize + 1;
    let hclen = reader.read_bits(4)? as usize + 4;

    let mut cl_lengths = [0u8; 19];
    for i in 0..hclen {
        cl_lengths[CL_ORDER[i]] = reader.read_bits(3)? as u8;
    }
    let cl_tree = HuffmanTree::from_lengths(&cl_lengths)?;

    let mut lengths = Vec::with_capacity(hlit + hdist);
    while lengths.len() < hlit + hdist {
        let sym = cl_tree.decode(reader)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let prev = *lengths
                    .last()
                    .ok_or_else(|| png_err("repeat code 16 with no previous length"))?;
                let rep = reader.read_bits(2)? as usize + 3;
                lengths.resize(lengths.len() + rep, prev);
            }
            17 => {
                let rep = reader.read_bits(3)? as usize + 3;
                lengths.resize(lengths.len() + rep, 0);
            }
            18 => {
                let rep = reader.read_bits(7)? as usize + 11;
                lengths.resize(lengths.len() + rep, 0);
            }
            _ => return Err(png_err("invalid code-length symbol")),
        }
    }

    if lengths.len() < hlit + hdist {
        return Err(png_err("incomplete dynamic Huffman lengths"));
    }
    let lit_tree = HuffmanTree::from_lengths(&lengths[..hlit])?;
    let dist_tree = HuffmanTree::from_lengths(&lengths[hlit..hlit + hdist])?;
    Ok((lit_tree, dist_tree))
}

fn inflate_huffman_block(
    reader: &mut BitReader<'_>,
    lit_tree: &HuffmanTree,
    dist_tree: &HuffmanTree,
    out: &mut Vec<u8>,
) -> Result<(), IoError> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    loop {
        let sym = lit_tree.decode(reader)?;
        match sym {
            0..=255 => out.push(sym as u8),
            256 => break,
            257..=285 => {
                let idx = usize::from(sym - 257);
                let len = LEN_BASE[idx] + reader.read_bits(LEN_EXTRA[idx])? as usize;
                let dist_sym = usize::from(dist_tree.decode(reader)?);
                if dist_sym >= DIST_BASE.len() {
                    return Err(png_err("invalid DEFLATE distance symbol"));
                }
                let dist = DIST_BASE[dist_sym] + reader.read_bits(DIST_EXTRA[dist_sym])? as usize;
                if dist == 0 || dist > out.len() {
                    return Err(png_err("DEFLATE back-reference out of bounds"));
                }
                for _ in 0..len {
                    let b = out[out.len() - dist];
                    out.push(b);
                }
            }
            _ => return Err(png_err("invalid DEFLATE literal/length symbol")),
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// BMP (24/32-bit uncompressed) & PPM (P6) decoders
// ---------------------------------------------------------------------------

fn decode_bmp(bytes: &[u8]) -> Result<TextureImage, IoError> {
    if bytes.len() < 54 {
        return Err(IoError::Parse {
            format: "BMP",
            line: None,
            message: "BMP header too short".to_string(),
        });
    }
    let pixel_offset =
        u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let width = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let raw_height = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
    let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
    let compression = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);

    if width <= 0 || raw_height == 0 || compression != 0 || (bpp != 24 && bpp != 32) {
        return Err(IoError::Parse {
            format: "BMP",
            line: None,
            message: "only uncompressed 24-bit and 32-bit BMP files are supported".to_string(),
        });
    }

    let w = width as usize;
    let h = raw_height.unsigned_abs() as usize;
    let top_down = raw_height < 0;
    let bytes_per_px = usize::from(bpp / 8);
    let row_stride = (w * bytes_per_px).div_ceil(4) * 4;
    if pixel_offset + row_stride * h > bytes.len() {
        return Err(IoError::Parse {
            format: "BMP",
            line: None,
            message: "truncated BMP pixel data".to_string(),
        });
    }

    let mut rgba = vec![255u8; w * h * 4];
    for y in 0..h {
        let src_y = if top_down { y } else { h - 1 - y };
        let row_start = pixel_offset + src_y * row_stride;
        for x in 0..w {
            let s = row_start + x * bytes_per_px;
            let d = (y * w + x) * 4;
            rgba[d] = bytes[s + 2];
            rgba[d + 1] = bytes[s + 1];
            rgba[d + 2] = bytes[s];
            rgba[d + 3] = if bytes_per_px == 4 { bytes[s + 3] } else { 255 };
        }
    }

    TextureImage::new(w as u32, h as u32, rgba).ok_or_else(|| IoError::Parse {
        format: "BMP",
        line: None,
        message: "invalid BMP dimensions".to_string(),
    })
}

fn decode_ppm(bytes: &[u8]) -> Result<TextureImage, IoError> {
    let mut pos = 2usize;
    let mut header_nums = Vec::with_capacity(3);
    while header_nums.len() < 3 {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < bytes.len() && bytes[pos] == b'#' {
            while pos < bytes.len() && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        let start = pos;
        while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if start == pos {
            return Err(IoError::Parse {
                format: "PPM",
                line: None,
                message: "incomplete PPM header".to_string(),
            });
        }
        let tok = std::str::from_utf8(&bytes[start..pos]).map_err(|_| IoError::Parse {
            format: "PPM",
            line: None,
            message: "invalid UTF-8 in PPM header".to_string(),
        })?;
        let val: u32 = tok.parse().map_err(|_| IoError::Parse {
            format: "PPM",
            line: None,
            message: format!("invalid PPM header integer '{tok}'"),
        })?;
        header_nums.push(val);
    }
    if pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }

    let (w, h, max_val) = (header_nums[0], header_nums[1], header_nums[2]);
    if w == 0 || h == 0 || max_val != 255 {
        return Err(IoError::Parse {
            format: "PPM",
            line: None,
            message: "unsupported PPM dimensions or max value".to_string(),
        });
    }
    let pixel_count = (w as usize) * (h as usize);
    if pos + pixel_count * 3 > bytes.len() {
        return Err(IoError::Parse {
            format: "PPM",
            line: None,
            message: "truncated PPM pixel buffer".to_string(),
        });
    }
    let mut rgba = Vec::with_capacity(pixel_count * 4);
    for rgb in bytes[pos..pos + pixel_count * 3].as_chunks::<3>().0 {
        rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
    }
    TextureImage::new(w, h, rgba).ok_or_else(|| IoError::Parse {
        format: "PPM",
        line: None,
        message: "invalid PPM image".to_string(),
    })
}

// ---------------------------------------------------------------------------
// Standard Base64 encoder & decoder (RFC 4648)
// ---------------------------------------------------------------------------

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encodes arbitrary bytes into standard Base64 without line wraps.
#[must_use]
pub fn base64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    let (chunks, rem) = data.as_chunks::<3>();
    for &[a, b, c] in chunks {
        let n = (u32::from(a) << 16) | (u32::from(b) << 8) | u32::from(c);
        out.push(B64_TABLE[((n >> 18) & 63) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 63) as usize] as char);
        out.push(B64_TABLE[((n >> 6) & 63) as usize] as char);
        out.push(B64_TABLE[(n & 63) as usize] as char);
    }
    match rem {
        [a] => {
            let n = u32::from(*a) << 16;
            out.push(B64_TABLE[((n >> 18) & 63) as usize] as char);
            out.push(B64_TABLE[((n >> 12) & 63) as usize] as char);
            out.push('=');
            out.push('=');
        }
        [a, b] => {
            let n = (u32::from(*a) << 16) | (u32::from(*b) << 8);
            out.push(B64_TABLE[((n >> 18) & 63) as usize] as char);
            out.push(B64_TABLE[((n >> 12) & 63) as usize] as char);
            out.push(B64_TABLE[((n >> 6) & 63) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// Decodes standard Base64 text (ignoring ASCII whitespace).
pub fn base64_decode(input: &str) -> Result<Vec<u8>, IoError> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;

    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => u32::from(b - b'A'),
            b'a'..=b'z' => u32::from(b - b'a' + 26),
            b'0'..=b'9' => u32::from(b - b'0' + 52),
            b'+' => 62,
            b'/' => 63,
            _ => {
                return Err(IoError::Parse {
                    format: "BASE64",
                    line: None,
                    message: format!("invalid Base64 byte 0x{b:02X}"),
                });
            }
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use foldcraft_core::generate_craft_dice_atlas;

    #[test]
    fn png_encode_and_decode_round_trip_is_bit_exact() {
        let atlas = generate_craft_dice_atlas();
        let encoded = encode_png(&atlas);
        assert!(encoded.starts_with(b"\x89PNG\r\n\x1a\n"));
        let decoded = decode_image_bytes(&encoded).expect("decode PNG");
        assert_eq!(decoded, atlas);
    }

    #[test]
    fn base64_round_trip_matches_original_bytes() {
        let sample = b"FoldCraft Papercraft Texture 12345!\x00\xFF\x80";
        let encoded = base64_encode(sample);
        let decoded = base64_decode(&encoded).expect("decode base64");
        assert_eq!(decoded, sample);
    }
}
