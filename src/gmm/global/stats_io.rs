//! Kaldi AccumDiagGmm standalone object for full mean, variance and weight updates.
use super::{invalid, put_float, put_size, BinaryModel, DiagGmmStats};
use crate::gmm::ModelText;
use pyo3::prelude::*;
use std::fmt::Write;

pub(super) fn read(bytes: &[u8]) -> PyResult<DiagGmmStats> {
    let (dim, k, flags, occ, means, vars);
    if let Some(data) = bytes.strip_prefix(b"\0B") {
        let mut r = BinaryModel(data);
        r.expect(b"<GMMACCS> <VECSIZE> ")?;
        dim = r.size()?;
        r.expect(b"<NUMCOMPONENTS> ")?;
        k = r.size()?;
        r.expect(b"<FLAGS> \xfe")?;
        flags = u16::from_le_bytes(r.take(2)?.try_into().unwrap());
        r.expect(b"<OCCUPANCY> ")?;
        occ = r.dense(false)?.remove(0);
        r.expect(b"<MEANACCS> ")?;
        means = r.dense(true)?;
        r.expect(b"<DIAGVARACCS> ")?;
        vars = r.dense(true)?;
        r.expect(b"</GMMACCS> ")?;
        if !r.0.is_empty() {
            return Err(invalid("trailing diagonal UBM accumulator data"));
        }
    } else {
        let mut r = ModelText(std::str::from_utf8(bytes).map_err(invalid)?);
        r.expect("<GMMACCS>")?;
        r.expect("<VECSIZE>")?;
        dim = r.positive_size()?;
        r.expect("<NUMCOMPONENTS>")?;
        k = r.positive_size()?;
        r.expect("<FLAGS>")?;
        flags = r.token()?.parse().map_err(invalid)?;
        r.expect("<OCCUPANCY>")?;
        occ = ModelText::numbers(r.block()?)?;
        r.expect("<MEANACCS>")?;
        means = r.matrix()?;
        r.expect("<DIAGVARACCS>")?;
        vars = r.matrix()?;
        r.expect("</GMMACCS>")?;
        r.finish()?;
    }
    if flags != 7
        || k == 0
        || dim == 0
        || occ.len() != k
        || occ.iter().any(|&v| v < 0.)
        || [&means, &vars]
            .iter()
            .any(|m| m.len() != k || m.iter().any(|r| r.len() != dim))
    {
        return Err(invalid(
            "invalid dimensions or unsupported flags in diagonal UBM statistics",
        ));
    }
    DiagGmmStats {
        occupancy: occ,
        first_moments: means,
        second_moments: vars,
        total_log_likelihood: 0.,
    }
    .checked()
}

pub(super) fn write(stats: &DiagGmmStats, binary: bool) -> PyResult<Vec<u8>> {
    let (k, dim) = stats.shape();
    let matrices = [
        ("<MEANACCS>", &stats.first_moments),
        ("<DIAGVARACCS>", &stats.second_moments),
    ];
    if !binary {
        let mut out =
            format!("<GMMACCS> <VECSIZE> {dim} <NUMCOMPONENTS> {k} <FLAGS> 7 <OCCUPANCY> [ ");
        for v in &stats.occupancy {
            write!(out, "{} ", *v as f32).unwrap();
        }
        out.push_str("]\n");
        for (tag, m) in matrices {
            writeln!(out, "{tag} [").unwrap();
            for row in m {
                for v in row {
                    write!(out, "{} ", *v as f32).unwrap();
                }
                out.push('\n');
            }
            out.push_str("]\n");
        }
        out.push_str("</GMMACCS>\n");
        return Ok(out.into_bytes());
    }
    let mut out = b"\0B<GMMACCS> <VECSIZE> ".to_vec();
    put_size(&mut out, dim)?;
    out.extend(b"<NUMCOMPONENTS> ");
    put_size(&mut out, k)?;
    out.extend(b"<FLAGS> \xfe\x07\x00<OCCUPANCY> FV ");
    put_size(&mut out, k)?;
    for &v in &stats.occupancy {
        put_float(&mut out, v)?;
    }
    for (tag, m) in matrices {
        out.extend(tag.as_bytes());
        out.extend(b" FM ");
        put_size(&mut out, k)?;
        put_size(&mut out, dim)?;
        for &v in m.iter().flatten() {
            put_float(&mut out, v)?;
        }
    }
    out.extend(b"</GMMACCS> ");
    Ok(out)
}
