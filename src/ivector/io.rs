//! Dense and packed symmetric fields in Kaldi's FullGmm and i-vector objects.
use super::{bad, Mat, VecD};
use crate::gmm::{put_size, BinaryModel};
use pyo3::prelude::*;
use std::fmt::Write as _;

pub(super) enum Reader<'a> {
    Binary(BinaryModel<'a>),
    Text(&'a str),
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> PyResult<Self> {
        Ok(if let Some(data) = data.strip_prefix(b"\0B") {
            Self::Binary(BinaryModel(data))
        } else {
            Self::Text(std::str::from_utf8(data).map_err(bad)?)
        })
    }
    fn word(&mut self) -> PyResult<&'a str> {
        match self {
            Self::Binary(r) => {
                let end =
                    r.0.iter()
                        .position(|v| *v == b' ')
                        .ok_or_else(|| bad("unterminated binary token"))?;
                std::str::from_utf8(&r.take(end + 1)?[..end]).map_err(bad)
            }
            Self::Text(s) => {
                let rest = s.trim_start();
                let n = rest.find(char::is_whitespace).unwrap_or(rest.len());
                if n == 0 {
                    return Err(bad("unexpected end of Kaldi object"));
                }
                *s = &rest[n..];
                Ok(&rest[..n])
            }
        }
    }
    pub fn expect(&mut self, tag: &str) -> PyResult<()> {
        if self.word()? != tag {
            return Err(bad(format!("expected {tag}")));
        }
        Ok(())
    }
    pub fn finish(&self) -> PyResult<()> {
        if match self {
            Self::Binary(r) => !r.0.is_empty(),
            Self::Text(s) => !s.trim().is_empty(),
        } {
            return Err(bad("unexpected data after Kaldi object"));
        }
        Ok(())
    }
    pub fn size(&mut self) -> PyResult<usize> {
        match self {
            Self::Binary(r) => r.size(),
            Self::Text(_) => self.word()?.parse::<usize>().map_err(bad),
        }
    }
    pub fn scalar(&mut self) -> PyResult<f64> {
        match self {
            Self::Binary(r) => r.scalar(),
            Self::Text(_) => self.word()?.parse().map_err(bad),
        }
    }
    pub fn vec(&mut self) -> PyResult<VecD> {
        Ok(VecD::from_vec(self.array(b'V')?.1))
    }
    pub fn mat(&mut self) -> PyResult<Mat> {
        let ((r, c), data) = self.array(b'M')?;
        Ok(Mat::from_row_slice(r, c, &data))
    }
    pub fn sym(&mut self) -> PyResult<Mat> {
        let ((d, _), data) = self.array(b'P')?;
        Ok(unpack(d, &data))
    }
    fn array(&mut self, kind: u8) -> PyResult<((usize, usize), Vec<f64>)> {
        if let Self::Text(s) = self {
            let (content, rest) = s
                .trim_start()
                .strip_prefix('[')
                .and_then(|s| s.split_once(']'))
                .ok_or_else(|| bad("expected bracketed array"))?;
            *s = rest;
            let rows: Vec<Vec<f64>> = content
                .split(['\n', ';'])
                .filter(|s| !s.trim().is_empty())
                .map(|r| {
                    r.split_whitespace()
                        .map(|v| v.parse().map_err(bad))
                        .collect::<PyResult<_>>()
                })
                .collect::<PyResult<_>>()?;
            let r = rows.len();
            let c = rows.first().map_or(0, Vec::len);
            if (kind == b'M' && rows.iter().any(|v| v.len() != c))
                || (kind == b'P' && rows.iter().enumerate().any(|(i, v)| v.len() != i + 1))
            {
                return Err(bad("irregular matrix shape"));
            }
            return Ok(((r, c), rows.into_iter().flatten().collect()));
        }
        let token = self.word()?.as_bytes();
        if token.len() != 2 || !b"FD".contains(&token[0]) || token[1] != kind {
            return Err(bad("unexpected Kaldi array type"));
        }
        let width = if token[0] == b'F' { 4 } else { 8 };
        let dim = self.size()?;
        let cols = match kind {
            b'M' => self.size()?,
            b'P' => dim,
            _ => 1,
        };
        let n = if kind == b'P' {
            dim.checked_mul(dim + 1).map(|v| v / 2)
        } else {
            dim.checked_mul(cols)
        }
        .and_then(|v| v.checked_mul(width))
        .ok_or_else(|| bad("Kaldi array size overflow"))?;
        let Self::Binary(r) = self else {
            unreachable!()
        };
        let bytes = r.take(n)?;
        let data = bytes
            .chunks_exact(width)
            .map(|b| {
                if width == 4 {
                    f64::from(f32::from_le_bytes(b.try_into().unwrap()))
                } else {
                    f64::from_le_bytes(b.try_into().unwrap())
                }
            })
            .collect();
        Ok(((dim, cols), data))
    }
}

pub(super) fn packed(m: &Mat) -> Vec<f64> {
    (0..m.nrows())
        .flat_map(|i| (0..=i).map(move |j| m[(i, j)]))
        .collect()
}
pub(super) fn unpack(d: usize, data: &[f64]) -> Mat {
    Mat::from_fn(d, d, |i, j| {
        let (r, c) = (i.max(j), i.min(j));
        data[r * (r + 1) / 2 + c]
    })
}

pub(super) struct Writer {
    pub data: Vec<u8>,
    binary: bool,
}

impl Writer {
    pub fn new(binary: bool) -> Self {
        Self {
            data: if binary { b"\0B".to_vec() } else { vec![] },
            binary,
        }
    }
    pub fn tag(&mut self, s: &str) {
        self.data.extend(s.as_bytes());
        self.data.push(b' ');
    }
    pub fn size(&mut self, n: usize) -> PyResult<()> {
        if self.binary {
            put_size(&mut self.data, n)
        } else {
            self.tag(&n.to_string());
            Ok(())
        }
    }
    pub fn scalar(&mut self, v: f64) {
        if self.binary {
            self.data.push(8);
            self.data.extend(v.to_le_bytes());
        } else {
            self.tag(&v.to_string());
        }
    }
    pub fn vec(&mut self, v: &VecD, single: bool) -> PyResult<()> {
        self.array(b'V', 1, v.len(), single, |_, j| v[j])
    }
    pub fn mat(&mut self, m: &Mat, single: bool) -> PyResult<()> {
        self.array(b'M', m.nrows(), m.ncols(), single, |i, j| m[(i, j)])
    }
    pub fn sym(&mut self, m: &Mat, single: bool) -> PyResult<()> {
        self.array(b'P', m.nrows(), m.ncols(), single, |i, j| m[(i, j)])
    }
    fn array(
        &mut self,
        kind: u8,
        rows: usize,
        cols: usize,
        single: bool,
        value: impl Fn(usize, usize) -> f64,
    ) -> PyResult<()> {
        if self.binary {
            self.data
                .extend([if single { b'F' } else { b'D' }, kind, b' ']);
            self.size(if kind == b'V' { cols } else { rows })?;
            if kind == b'M' {
                self.size(cols)?;
            }
        } else {
            self.data.extend(b"[ ");
        }
        for i in 0..rows {
            let mut line = String::new();
            if !self.binary && kind != b'V' {
                line.push('\n');
            }
            for j in 0..if kind == b'P' { i + 1 } else { cols } {
                let v = value(i, j);
                if self.binary {
                    if single {
                        self.data.extend((v as f32).to_le_bytes());
                    } else {
                        self.data.extend(v.to_le_bytes());
                    }
                } else {
                    write!(line, "{} ", if single { f64::from(v as f32) } else { v }).unwrap();
                }
            }
            if !self.binary {
                self.data.extend(line.as_bytes());
            }
        }
        if !self.binary {
            self.data.extend(b"]\n");
        }
        Ok(())
    }
}
