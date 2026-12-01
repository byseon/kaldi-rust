//! Kaldi little-endian binary table matrix objects. The integer intervals in
//! CM are those of kaldi/src/matrix/compressed-matrix.cc.
//!
//! Adapted in Rust from the Apache-2.0 Kaldi implementation.
//! Copyright 2012 Johns Hopkins University (author: Daniel Povey), Frantisek Skala, Wei Shi.
//! Copyright 2015 Tom Ko. See licenses/Kaldi-COPYING.txt.
#[derive(Clone, Copy, PartialEq)]
enum Format {
    Fm,
    Dm,
    Cm,
    Cm2,
    Cm3,
}

pub struct Header {
    format: Format,
    pub rows: usize,
    pub cols: usize,
    min: f32,
    range: f32,
    pub header_size: usize,
    pub payload_size: usize,
}

fn int(bytes: &[u8]) -> i32 {
    i32::from_le_bytes(bytes.try_into().unwrap())
}
fn float(bytes: &[u8]) -> f32 {
    f32::from_le_bytes(bytes.try_into().unwrap())
}
fn uint16(bytes: &[u8]) -> u16 {
    u16::from_le_bytes(bytes.try_into().unwrap())
}

impl Header {
    pub fn parse(input: &[u8]) -> Result<Self, String> {
        let (format, tag) = [
            (Format::Fm, &b"\0BFM "[..]),
            (Format::Dm, b"\0BDM "),
            (Format::Cm, b"\0BCM "),
            (Format::Cm2, b"\0BCM2 "),
            (Format::Cm3, b"\0BCM3 "),
        ]
        .into_iter()
        .find(|(_, tag)| input.starts_with(tag))
        .ok_or("invalid Kaldi binary matrix token")?;
        let compressed = !matches!(format, Format::Fm | Format::Dm);
        let header_size = tag.len() + if compressed { 16 } else { 10 };
        let info = input
            .get(tag.len()..header_size)
            .ok_or("truncated matrix header")?;
        let (min, range, rows, cols) = if compressed {
            (
                float(&info[..4]),
                float(&info[4..8]),
                int(&info[8..12]),
                int(&info[12..]),
            )
        } else {
            if info[0] != 4 || info[5] != 4 {
                return Err("invalid matrix dimension marker".into());
            }
            (0.0, 0.0, int(&info[1..5]), int(&info[6..]))
        };
        if rows < 0 || cols < 0 || (rows == 0) != (cols == 0) {
            return Err("invalid matrix shape".into());
        }
        if compressed && rows != 0 && (!min.is_finite() || !range.is_finite() || range < 0.0) {
            return Err("invalid compressed matrix range".into());
        }
        let (rows, cols) = (rows as usize, cols as usize);
        let width = match format {
            Format::Fm => 4,
            Format::Dm => 8,
            Format::Cm2 => 2,
            _ => 1,
        };
        let col_header = usize::from(format == Format::Cm) * 8;
        let payload_size = rows
            .checked_mul(width)
            .and_then(|n| n.checked_add(col_header))
            .and_then(|n| n.checked_mul(cols))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or("matrix size overflow")?;
        Ok(Self {
            format,
            rows,
            cols,
            min,
            range,
            header_size,
            payload_size,
        })
    }
}

/// Serialize frame-major BaseFloat output without promoting a potentially large score matrix.
pub(crate) fn encode_scores(
    rows: usize,
    cols: usize,
    values: impl Iterator<Item = f32>,
) -> Result<Vec<u8>, String> {
    let mut bytes = b"\0BFM ".to_vec();
    for dim in [rows, cols] {
        bytes.push(4);
        bytes.extend(
            i32::try_from(dim)
                .map_err(|_| "score dimension exceeds int32")?
                .to_le_bytes(),
        );
    }
    bytes.extend(values.flat_map(f32::to_le_bytes));
    Ok(bytes)
}

pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

fn expand16(min: f32, range: f32, x: u16) -> f32 {
    (range * (1.0f32 / 65535.0)).mul_add(f32::from(x), min)
}

fn expand8(p: &[f32; 4], value: u8) -> f32 {
    let (seg, base, size) = if value <= 64 {
        (0, 0, 64.0)
    } else if value <= 192 {
        (1, 64, 128.0)
    } else {
        (2, 192, 63.0)
    };
    let diff = (p[seg + 1] - p[seg]) * f32::from(value - base);
    f64::from(diff).mul_add(1.0 / size, f64::from(p[seg])) as f32
}

pub fn decode(input: &[u8]) -> Result<Matrix, String> {
    let h = Header::parse(input)?;
    let bytes = &input[h.header_size..];
    if bytes.len() != h.payload_size {
        return Err("matrix payload length mismatch".into());
    }
    let count = h.rows * h.cols;
    let data = match h.format {
        Format::Fm => bytes.chunks_exact(4).map(|b| f64::from(float(b))).collect(),
        Format::Dm => bytes
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
            .collect(),
        Format::Cm2 => {
            let step = (f64::from(h.range) / 65535.0) as f32;
            bytes
                .chunks_exact(2)
                .map(|b| f64::from(step.mul_add(f32::from(uint16(b)), h.min)))
                .collect()
        }
        Format::Cm3 => {
            let step = (f64::from(h.range) / 255.0) as f32;
            bytes
                .iter()
                .map(|b| f64::from(step.mul_add(f32::from(*b), h.min)))
                .collect()
        }
        Format::Cm => {
            let (headers, values) = bytes.split_at(h.cols * 8);
            let mut data = vec![0.0; count];
            for (col, header) in headers.chunks_exact(8).enumerate() {
                let p = std::array::from_fn(|i| {
                    expand16(h.min, h.range, uint16(&header[i * 2..i * 2 + 2]))
                });
                for row in 0..h.rows {
                    data[row * h.cols + col] = f64::from(expand8(&p, values[col * h.rows + row]));
                }
            }
            data
        }
    };
    Ok(Matrix {
        rows: h.rows,
        cols: h.cols,
        data,
    })
}

impl Matrix {
    pub fn from_rows(rows: Vec<Vec<f64>>) -> Result<Self, String> {
        let cols = rows.first().map_or(0, Vec::len);
        if (!rows.is_empty() && cols == 0)
            || rows.iter().any(|r| r.len() != cols)
            || i32::try_from(rows.len()).is_err()
            || i32::try_from(cols).is_err()
        {
            return Err("invalid matrix shape".into());
        }
        Ok(Self {
            rows: rows.len(),
            cols,
            data: rows.into_iter().flatten().collect(),
        })
    }

    pub fn into_rows(self) -> Vec<Vec<f64>> {
        self.data
            .chunks(self.cols.max(1))
            .map(|r| r.to_vec())
            .collect()
    }

    pub fn encode(
        &self,
        compress: bool,
        double_precision: bool,
        method: u8,
    ) -> Result<Vec<u8>, String> {
        if compress {
            return self.compress(method);
        }
        let mut out = if double_precision {
            b"\0BDM ".to_vec()
        } else {
            b"\0BFM ".to_vec()
        };
        for dim in [self.rows, self.cols] {
            out.push(4);
            out.extend((dim as i32).to_le_bytes());
        }
        for &v in &self.data {
            if double_precision {
                out.extend(v.to_le_bytes());
            } else {
                out.extend((v as f32).to_le_bytes());
            }
        }
        Ok(out)
    }

    fn compress(&self, method: u8) -> Result<Vec<u8>, String> {
        let method = if method == 1 {
            if self.rows > 8 {
                2
            } else {
                3
            }
        } else {
            method
        };
        let mut out = match method {
            2 => b"\0BCM ".to_vec(),
            3 | 4 => b"\0BCM2 ".to_vec(),
            5..=7 => b"\0BCM3 ".to_vec(),
            _ => return Err("invalid compression method".into()),
        };
        let data: Vec<f32> = self.data.iter().map(|&v| v as f32).collect();
        if data.iter().any(|v| !v.is_finite()) {
            return Err("cannot compress nonfinite values".into());
        }
        let (min, range) = match method {
            4 => (-32768.0, 65535.0),
            6 => (0.0, 255.0),
            7 => (0.0, 1.0),
            _ if data.is_empty() => (0.0, 0.0),
            _ => {
                let min = data.iter().copied().fold(f32::INFINITY, f32::min);
                let mut max = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                if max == min {
                    max = (f64::from(min) + 1.0 + f64::from(min.abs())) as f32;
                }
                (min, max - min)
            }
        };
        if !range.is_finite() {
            return Err("compressed matrix range overflow".into());
        }
        out.extend(min.to_le_bytes());
        out.extend(range.to_le_bytes());
        out.extend((self.rows as i32).to_le_bytes());
        out.extend((self.cols as i32).to_le_bytes());
        let quant = |v: f32, steps: f32| -> u16 {
            (f64::from(((v - min) / range).clamp(0.0, 1.0) * steps) + 0.499) as u16
        };
        if method != 2 {
            for v in data {
                if method <= 4 {
                    out.extend(quant(v, 65535.0).to_le_bytes());
                } else {
                    out.push(quant(v, 255.0) as u8);
                }
            }
            return Ok(out);
        }
        let pos = out.len();
        out.resize(pos + 8 * self.cols, 0);
        for col in 0..self.cols {
            let vals = data[col..].iter().step_by(self.cols).copied();
            let mut sorted: Vec<_> = vals.clone().collect();
            sorted.sort_unstable_by(f32::total_cmp);
            let n = self.rows;
            let indices = if n >= 5 {
                [0, n / 4, 3 * (n / 4), n - 1]
            } else {
                [0, 1, 2, 3]
            };
            let mut prev = 0;
            let mut p = [0.0; 4];
            for (i, &ix) in indices.iter().enumerate() {
                let q = sorted
                    .get(ix)
                    .map_or(0, |&v| quant(v, 65535.0))
                    .clamp(prev, 65532 + i as u16);
                prev = q.saturating_add(1);
                let at = pos + 8 * col + i * 2;
                out[at..at + 2].copy_from_slice(&q.to_le_bytes());
                p[i] = expand16(min, range, q);
            }
            for v in vals {
                let (seg, base, size): (usize, u8, u8) = if v < p[1] {
                    (0, 0, 64)
                } else if v < p[2] {
                    (1, 64, 128)
                } else {
                    (2, 192, 63)
                };
                let scaled = (v - p[seg]) / (p[seg + 1] - p[seg]) * f32::from(size);
                let bucket = ((f64::from(scaled) + 0.5) as i32).clamp(0, i32::from(size));
                out.push(base + bucket as u8);
            }
        }
        Ok(out)
    }
}
