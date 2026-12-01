//! Kaldi binary NnetChainExample reader/writer. Keep compressed matrices and
//! compact FSTs in their original representation until a transform needs them.
use super::compact::Compact;
use crate::feature_archive::codec as matrix;
use crate::mono::Output;
use crate::train_graph_model::invalid;
use pyo3::{prelude::*, types::PyBytes};

pub(super) struct Reader<'a, 'py>(pub(super) &'a Bound<'py, PyAny>);

impl Reader<'_, '_> {
    pub(super) fn take(&self, len: usize) -> PyResult<Vec<u8>> {
        let mut result = Vec::new();
        while result.len() < len {
            let bytes = self.0.call1(((len - result.len()).min(1 << 20),))?;
            let chunk = bytes.cast::<PyBytes>()?.as_bytes();
            if chunk.is_empty() {
                return Err(invalid("truncated binary chain example"));
            }
            result.extend_from_slice(chunk);
        }
        Ok(result)
    }
    pub(super) fn expect(&self, token: &[u8]) -> PyResult<()> {
        if self.take(token.len())? != token {
            return Err(invalid(format!(
                "expected {:?} in chain example",
                String::from_utf8_lossy(token)
            )));
        }
        Ok(())
    }
    fn token(&self) -> PyResult<String> {
        let mut data = Vec::new();
        loop {
            let byte = self.take(1)?[0];
            if byte.is_ascii_whitespace() && !data.is_empty() {
                break;
            }
            if !byte.is_ascii_whitespace() {
                data.push(byte);
            }
        }
        String::from_utf8(data).map_err(invalid)
    }
    fn integer(&self) -> PyResult<i32> {
        let field = self.take(5)?;
        if field[0] != 4 {
            return Err(invalid("expected 32-bit integer in chain example"));
        }
        Ok(i32::from_le_bytes(field[1..].try_into().unwrap()))
    }
    fn count(&self) -> PyResult<usize> {
        usize::try_from(self.integer()?).map_err(invalid)
    }
    fn indexes(&self) -> PyResult<Vec<Index>> {
        self.expect(b"<I1V> ")?;
        let mut indexes = Vec::new();
        let mut index = Index::default();
        for _ in 0..self.count()? {
            let delta = self.take(1)?[0] as i8;
            match delta {
                -124..=124 => {
                    index.t = index
                        .t
                        .checked_add(i32::from(delta))
                        .ok_or_else(|| invalid("index overflow"))?
                }
                127 => {
                    index = Index {
                        n: self.integer()?,
                        t: self.integer()?,
                        x: self.integer()?,
                    }
                }
                _ => return Err(invalid("invalid index encoding")),
            }
            indexes.push(index);
        }
        Ok(indexes)
    }
}

#[derive(Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Index {
    pub(super) n: i32,
    pub(super) t: i32,
    pub(super) x: i32,
}

fn write_indexes(out: &mut Output, indexes: &[Index]) -> PyResult<()> {
    out.token("<I1V>");
    out.int(i32::try_from(indexes.len()).map_err(invalid)?);
    let mut prev = Index::default();
    for &idx in indexes {
        let delta = i64::from(idx.t) - i64::from(prev.t);
        if idx.n == prev.n && idx.x == prev.x && (-124..=124).contains(&delta) {
            out.bytes.push(delta as i8 as u8);
        } else {
            out.bytes.push(127);
            for v in [idx.n, idx.t, idx.x] {
                out.int(v);
            }
        }
        prev = idx;
    }
    Ok(())
}

pub(super) struct Input {
    pub(super) name: String,
    pub(super) indexes: Vec<Index>,
    pub(super) cols: usize,
    pub(super) matrix: Vec<u8>,
}
pub(super) struct Supervision {
    pub(super) name: String,
    pub(super) indexes: Vec<Index>,
    pub(super) weight: f32,
    pub(super) sequences: usize,
    pub(super) frames: usize,
    pub(super) pdfs: usize,
    pub(super) fst: Compact,
    pub(super) alignment: Vec<u8>,
    pub(super) deriv: Vec<f32>,
}
pub(super) struct Example {
    pub(super) inputs: Vec<Input>,
    pub(super) outputs: Vec<Supervision>,
}

impl Input {
    fn read(r: &Reader<'_, '_>) -> PyResult<Self> {
        r.expect(b"<NnetIo> ")?;
        let name = r.token()?;
        let indexes = r.indexes()?;
        let tag = r.token()?;
        let n = match tag.as_str() {
            "FM" | "DM" => 10,
            "CM" | "CM2" | "CM3" => 16,
            _ => return Err(invalid(format!("unsupported chain input matrix {tag}"))),
        };
        let mut matrix = format!("\0B{tag} ").into_bytes();
        matrix.extend(r.take(n)?);
        let header = matrix::Header::parse(&matrix).map_err(invalid)?;
        if indexes.len() != header.rows || indexes.is_empty() {
            return Err(invalid("chain input index/matrix shape mismatch"));
        }
        matrix.extend(r.take(header.payload_size)?);
        r.expect(b"</NnetIo> ")?;
        Ok(Self {
            name,
            indexes,
            cols: header.cols,
            matrix,
        })
    }

    fn write(&self, out: &mut Output) -> PyResult<()> {
        out.token("<NnetIo>");
        out.token(&self.name);
        write_indexes(out, &self.indexes)?;
        out.bytes.extend_from_slice(&self.matrix[2..]);
        out.token("</NnetIo>");
        Ok(())
    }
}

impl Supervision {
    pub(super) fn read_body(r: &Reader<'_, '_>) -> PyResult<Self> {
        r.expect(b"<Supervision> <Weight> ")?;
        let weight = f32::from_bits(r.integer()? as u32);
        r.expect(b"<NumSequences> ")?;
        let sequences = r.count()?;
        r.expect(b"<FramesPerSeq> ")?;
        let frames = r.count()?;
        r.expect(b"<LabelDim> ")?;
        let pdfs = r.count()?;
        if sequences == 0 || pdfs == 0 || frames == 0 {
            return Err(invalid("invalid supervision dimensions"));
        }
        r.expect(b"<End2End> F")?;
        let fst = Compact::read(r)?;
        let mut tag = r.token()?;
        let mut alignment = Vec::new();
        if tag == "<AlignmentPdfs>" {
            alignment = r.take(r.count()? * 4)?;
            tag = r.token()?;
        }
        if tag != "</Supervision>" {
            return Err(invalid("unterminated chain supervision"));
        }
        Ok(Self {
            name: String::new(),
            indexes: vec![],
            weight,
            sequences,
            frames,
            pdfs,
            fst,
            alignment,
            deriv: vec![],
        })
    }
    fn read(r: &Reader<'_, '_>) -> PyResult<Self> {
        r.expect(b"<NnetChainSup> ")?;
        let name = r.token()?;
        let indexes = r.indexes()?;
        let mut sup = Self::read_body(r)?;
        let (sequences, frames, pdfs) = (sup.sequences, sup.frames, sup.pdfs);
        if sequences == 0
            || frames < 2
            || pdfs == 0
            || sequences.checked_mul(frames) != Some(indexes.len())
        {
            return Err(invalid("invalid chain supervision dimensions"));
        }
        let start = i64::from(indexes[0].t);
        let stride = i64::from(indexes[sequences].t) - start;
        if stride <= 0
            || indexes.iter().enumerate().any(|(i, idx)| {
                idx.x != 0
                    || idx.n as usize != i % sequences
                    || i64::from(idx.t) != start + (i / sequences) as i64 * stride
            })
        {
            return Err(invalid("invalid chain supervision indexes"));
        }
        let mut deriv = Vec::new();
        match r.token()?.as_str() {
            "<DW>" => {
                r.expect(&[1])?;
                let len = i32::from_le_bytes(r.take(4)?.try_into().unwrap());
                deriv = r
                    .take(usize::try_from(len).map_err(invalid)?)?
                    .into_iter()
                    .map(|v| f32::from(v) / 255.0)
                    .collect();
                r.expect(b"</NnetChainSup> ")?;
            }
            "<DW2>" => {
                let vec_type = r.token()?;
                let len = r.count()?;
                deriv = match vec_type.as_str() {
                    "FV" => r
                        .take(len * 4)?
                        .chunks_exact(4)
                        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                        .collect(),
                    "DV" => r
                        .take(len * 8)?
                        .chunks_exact(8)
                        .map(|v| f64::from_le_bytes(v.try_into().unwrap()) as f32)
                        .collect(),
                    _ => return Err(invalid("invalid supervision derivative vector")),
                };
                r.expect(b"</NnetChainSup> ")?;
            }
            "</NnetChainSup>" => (),
            _ => return Err(invalid("unexpected supervision field")),
        }
        if !deriv.is_empty()
            && (deriv.len() != indexes.len() || deriv.iter().any(|x| !x.is_finite() || *x < 0.))
        {
            return Err(invalid("invalid supervision derivative weights"));
        }
        sup.indexes = indexes;
        sup.name = name;
        sup.deriv = deriv;
        Ok(sup)
    }
    fn write(&self, out: &mut Output) -> PyResult<()> {
        out.token("<NnetChainSup>");
        out.token(&self.name);
        write_indexes(out, &self.indexes)?;
        out.token("<Supervision>");
        out.token("<Weight>");
        out.int(self.weight.to_bits() as i32);
        out.token("<NumSequences>");
        out.int(self.sequences as i32);
        out.token("<FramesPerSeq>");
        out.int(self.frames as i32);
        out.token("<LabelDim>");
        out.int(self.pdfs as i32);
        out.token("<End2End>");
        out.bytes.push(b'F');
        self.fst.write(&mut out.bytes);
        if !self.alignment.is_empty() {
            out.token("<AlignmentPdfs>");
            out.int((self.alignment.len() / 4) as i32);
            out.bytes.extend_from_slice(&self.alignment);
        }
        out.token("</Supervision>");
        out.token("<DW2>");
        out.dense(&self.deriv, false);
        out.token("</NnetChainSup>");
        Ok(())
    }
}

impl Example {
    pub(super) fn read(stream: &Bound<'_, PyAny>) -> PyResult<Self> {
        let read = stream.getattr("read")?;
        let r = Reader(&read);
        r.expect(b"\0B<Nnet3ChainEg> <NumInputs> ")?;
        let ni = r.count()?;
        if ni == 0 || ni > 1_000_000 {
            return Err(invalid("invalid number of chain example inputs"));
        }
        let inputs = (0..ni).map(|_| Input::read(&r)).collect::<PyResult<_>>()?;
        r.expect(b"<NumOutputs> ")?;
        let no = r.count()?;
        if no == 0 || no > 1_000_000 {
            return Err(invalid("invalid number of chain example outputs"));
        }
        let outputs = (0..no)
            .map(|_| Supervision::read(&r))
            .collect::<PyResult<_>>()?;
        r.expect(b"</Nnet3ChainEg> ")?;
        Ok(Self { inputs, outputs })
    }

    pub(super) fn bytes(&self) -> PyResult<Vec<u8>> {
        let mut out = Output::new(true);
        out.token("<Nnet3ChainEg>");
        out.token("<NumInputs>");
        out.int(self.inputs.len() as i32);
        for input in &self.inputs {
            input.write(&mut out)?;
        }
        out.token("<NumOutputs>");
        out.int(self.outputs.len() as i32);
        for sup in &self.outputs {
            sup.write(&mut out)?;
        }
        out.token("</Nnet3ChainEg>");
        Ok(out.bytes)
    }
}
