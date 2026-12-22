//! NumPy `.npy` v1 (little-endian, C-order). No extra crate.
//!
//! Header is a Python dict padded so `10 + header.len()` is a multiple of 64.

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

const MAGIC: &[u8] = b"\x93NUMPY";

#[derive(Debug)]
pub struct NpyError(pub String);

impl std::fmt::Display for NpyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for NpyError {}

impl From<std::io::Error> for NpyError {
    fn from(e: std::io::Error) -> Self {
        NpyError(e.to_string())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    U8,
    U16,
    U64,
    I64,
}

impl Dtype {
    fn descr(self) -> &'static str {
        match self {
            Dtype::F32 => "<f4",
            Dtype::U8 => "|u1",
            Dtype::U16 => "<u2",
            Dtype::U64 => "<u8",
            Dtype::I64 => "<i8",
        }
    }

    fn size(self) -> usize {
        match self {
            Dtype::F32 => 4,
            Dtype::U8 => 1,
            Dtype::U16 => 2,
            Dtype::U64 => 8,
            Dtype::I64 => 8,
        }
    }

    fn parse(s: &str) -> Result<Self, NpyError> {
        match s {
            "<f4" | "<f32" => Ok(Dtype::F32),
            "|u1" | "u1" | "|i1" => Ok(Dtype::U8),
            "<u2" => Ok(Dtype::U16),
            "<u8" => Ok(Dtype::U64),
            "<i8" => Ok(Dtype::I64),
            other => Err(NpyError(format!("unsupported npy dtype {other}"))),
        }
    }
}

pub fn write_npy(
    path: impl AsRef<Path>,
    dtype: Dtype,
    shape: &[usize],
    data: &[u8],
) -> Result<(), NpyError> {
    let n: usize = shape.iter().product();
    let expect = n * dtype.size();
    if data.len() != expect {
        return Err(NpyError(format!(
            "{}: data {} bytes, expected {expect} for shape {shape:?}",
            path.as_ref().display(),
            data.len()
        )));
    }
    let shape_s = shape
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let shape_s = if shape.len() == 1 {
        format!("({shape_s},)")
    } else {
        format!("({shape_s})")
    };
    let mut header = format!(
        "{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_s}, }}",
        descr = dtype.descr(),
    );
    // prefix = magic(6)+ver(2)+hdrlen(2) = 10; 10+header must be % 64 == 0, header ends with \n
    let pad = (64 - ((10 + header.len() + 1) % 64)) % 64;
    header.push_str(&" ".repeat(pad));
    header.push('\n');
    debug_assert_eq!((10 + header.len()) % 64, 0);

    let mut f = File::create(path.as_ref())?;
    f.write_all(MAGIC)?;
    f.write_all(&[1u8, 0])?; // v1.0
    let hl = header.len() as u16;
    f.write_all(&hl.to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    f.write_all(data)?;
    Ok(())
}

pub fn write_f32_2d(
    path: impl AsRef<Path>,
    rows: usize,
    cols: usize,
    data: &[f32],
) -> Result<(), NpyError> {
    if data.len() != rows * cols {
        return Err(NpyError(format!(
            "f32 2d len {} != {rows}*{cols}",
            data.len()
        )));
    }
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    write_npy(path, Dtype::F32, &[rows, cols], &bytes)
}

pub fn write_u16_2d(
    path: impl AsRef<Path>,
    rows: usize,
    cols: usize,
    data: &[u16],
) -> Result<(), NpyError> {
    if data.len() != rows * cols {
        return Err(NpyError(format!(
            "u16 2d len {} != {rows}*{cols}",
            data.len()
        )));
    }
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    write_npy(path, Dtype::U16, &[rows, cols], &bytes)
}

pub fn write_u64_1d(path: impl AsRef<Path>, data: &[u64]) -> Result<(), NpyError> {
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    write_npy(path, Dtype::U64, &[data.len()], &bytes)
}

pub fn write_u16_1d(path: impl AsRef<Path>, data: &[u16]) -> Result<(), NpyError> {
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    write_npy(path, Dtype::U16, &[data.len()], &bytes)
}

pub fn write_u8_1d(path: impl AsRef<Path>, data: &[u8]) -> Result<(), NpyError> {
    write_npy(path, Dtype::U8, &[data.len()], data)
}

pub fn write_f32_1d(path: impl AsRef<Path>, data: &[f32]) -> Result<(), NpyError> {
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    write_npy(path, Dtype::F32, &[data.len()], &bytes)
}

pub fn write_i64_1d(path: impl AsRef<Path>, data: &[i64]) -> Result<(), NpyError> {
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    write_npy(path, Dtype::I64, &[data.len()], &bytes)
}

pub struct NpyArray {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

pub fn read_npy(path: impl AsRef<Path>) -> Result<NpyArray, NpyError> {
    let mut f = File::open(path.as_ref())?;
    let mut magic = [0u8; 6];
    f.read_exact(&mut magic)?;
    if magic != MAGIC {
        return Err(NpyError(format!(
            "{}: not an npy file",
            path.as_ref().display()
        )));
    }
    let mut ver = [0u8; 2];
    f.read_exact(&mut ver)?;
    let header_len = if ver[0] == 1 {
        let mut b = [0u8; 2];
        f.read_exact(&mut b)?;
        u16::from_le_bytes(b) as usize
    } else if ver[0] == 2 {
        let mut b = [0u8; 4];
        f.read_exact(&mut b)?;
        u32::from_le_bytes(b) as usize
    } else {
        return Err(NpyError(format!("npy version {}.{}", ver[0], ver[1])));
    };
    let mut header = vec![0u8; header_len];
    f.read_exact(&mut header)?;
    let header = String::from_utf8_lossy(&header);
    let descr = parse_quoted(&header, "descr")?;
    let dtype = Dtype::parse(&descr)?;
    let shape = parse_shape(&header)?;
    let mut data = Vec::new();
    f.read_to_end(&mut data)?;
    let n: usize = shape.iter().product();
    if data.len() != n * dtype.size() {
        return Err(NpyError(format!(
            "{}: payload {} bytes, expected {}",
            path.as_ref().display(),
            data.len(),
            n * dtype.size()
        )));
    }
    Ok(NpyArray { dtype, shape, data })
}

pub fn read_f32_2d(path: impl AsRef<Path>) -> Result<(usize, usize, Vec<f32>), NpyError> {
    let a = read_npy(path)?;
    if a.dtype != Dtype::F32 || a.shape.len() != 2 {
        return Err(NpyError("expected f32 2d".into()));
    }
    let rows = a.shape[0];
    let cols = a.shape[1];
    let mut out = vec![0.0f32; rows * cols];
    for (i, chunk) in a.data.chunks_exact(4).enumerate() {
        out[i] = f32::from_le_bytes(chunk.try_into().unwrap());
    }
    Ok((rows, cols, out))
}

pub fn read_u16_2d(path: impl AsRef<Path>) -> Result<(usize, usize, Vec<u16>), NpyError> {
    let a = read_npy(path)?;
    if a.dtype != Dtype::U16 || a.shape.len() != 2 {
        return Err(NpyError("expected u16 2d".into()));
    }
    let rows = a.shape[0];
    let cols = a.shape[1];
    let mut out = vec![0u16; rows * cols];
    for (i, chunk) in a.data.chunks_exact(2).enumerate() {
        out[i] = u16::from_le_bytes(chunk.try_into().unwrap());
    }
    Ok((rows, cols, out))
}

pub fn read_u8_1d(path: impl AsRef<Path>) -> Result<Vec<u8>, NpyError> {
    let a = read_npy(path)?;
    if a.dtype != Dtype::U8 {
        return Err(NpyError("expected u8".into()));
    }
    Ok(a.data)
}

pub fn read_u16_1d(path: impl AsRef<Path>) -> Result<Vec<u16>, NpyError> {
    let a = read_npy(path)?;
    if a.dtype != Dtype::U16 {
        return Err(NpyError("expected u16".into()));
    }
    Ok(a.data
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

pub fn read_f32_1d(path: impl AsRef<Path>) -> Result<Vec<f32>, NpyError> {
    let a = read_npy(path)?;
    if a.dtype != Dtype::F32 {
        return Err(NpyError("expected f32".into()));
    }
    Ok(a.data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

pub fn read_u64_1d(path: impl AsRef<Path>) -> Result<Vec<u64>, NpyError> {
    let a = read_npy(path)?;
    if a.dtype != Dtype::U64 {
        return Err(NpyError("expected u64".into()));
    }
    Ok(a.data
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

pub fn read_i64_1d(path: impl AsRef<Path>) -> Result<Vec<i64>, NpyError> {
    let a = read_npy(path)?;
    if a.dtype != Dtype::I64 {
        return Err(NpyError("expected i64".into()));
    }
    Ok(a.data
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn parse_quoted(header: &str, key: &str) -> Result<String, NpyError> {
    let pat = format!("'{key}':");
    let i = header
        .find(&pat)
        .ok_or_else(|| NpyError(format!("npy header missing {key}")))?;
    let rest = &header[i + pat.len()..];
    let rest = rest.trim_start();
    let quote = rest.as_bytes().first().copied();
    if quote != Some(b'\'') && quote != Some(b'"') {
        return Err(NpyError(format!("npy {key} not quoted")));
    }
    let q = rest.chars().next().unwrap();
    let rest = &rest[q.len_utf8()..];
    let end = rest
        .find(q)
        .ok_or_else(|| NpyError(format!("npy {key} unterminated")))?;
    Ok(rest[..end].to_string())
}

fn parse_shape(header: &str) -> Result<Vec<usize>, NpyError> {
    let i = header
        .find("'shape':")
        .ok_or_else(|| NpyError("npy header missing shape".into()))?;
    let rest = &header[i + 8..];
    let start = rest
        .find('(')
        .ok_or_else(|| NpyError("npy shape not a tuple".into()))?;
    let end = rest[start..]
        .find(')')
        .ok_or_else(|| NpyError("npy shape unterminated".into()))?;
    let inner = &rest[start + 1..start + end];
    let mut shape = Vec::new();
    for part in inner.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        shape.push(
            p.parse::<usize>()
                .map_err(|_| NpyError(format!("npy shape dim {p}")))?,
        );
    }
    Ok(shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_roundtrip_f32_2d() {
        let dir = std::env::temp_dir().join(format!("kestrel-npy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.npy");
        let data = vec![1.0f32, -2.5, 3.25, 0.0];
        write_f32_2d(&p, 2, 2, &data).unwrap();
        let (r, c, got) = read_f32_2d(&p).unwrap();
        assert_eq!((r, c), (2, 2));
        assert_eq!(got, data);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn npy_header_aligned() {
        let dir = std::env::temp_dir().join(format!("kestrel-npy-h-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("b.npy");
        write_u8_1d(&p, &[1, 2, 3]).unwrap();
        assert_eq!(read_u8_1d(&p).unwrap(), vec![1, 2, 3]);
        let bytes = std::fs::read(&p).unwrap();
        assert_eq!(&bytes[..6], MAGIC);
        let hl = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        assert_eq!((10 + hl) % 64, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
