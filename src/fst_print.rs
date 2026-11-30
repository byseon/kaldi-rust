//! OpenFst text output and label projection for the Kaldi LM-rescoring recipes.
use crate::arpa::Symbols as TextSymbols;
use crate::fst_tools::{load_vector, save_vector, Symbols};
use crate::gmm::BinaryModel;
use crate::train_graph_model::invalid;
use pyo3::{prelude::*, types::PyBytes};
use rustfst::prelude::*;
use std::collections::BTreeMap;
use std::io::Write;

type Names = BTreeMap<u32, Vec<u8>>;

fn symbols(file: &str, embedded: &[u8]) -> PyResult<Option<Names>> {
    if !file.is_empty() {
        return Ok(Some(
            TextSymbols::load(file)?
                .ids
                .into_iter()
                .map(|(name, id)| (id, name.into_bytes()))
                .collect(),
        ));
    }
    if embedded.is_empty() {
        return Ok(None);
    }
    fn number(r: &mut BinaryModel<'_>) -> PyResult<usize> {
        usize::try_from(i64::from_le_bytes(r.take(8)?.try_into().unwrap())).map_err(invalid)
    }
    fn string<'a>(r: &mut BinaryModel<'a>) -> PyResult<&'a [u8]> {
        let n = u32::from_le_bytes(r.take(4)?.try_into().unwrap());
        r.take(n as usize)
    }
    let mut r = BinaryModel(embedded);
    r.take(4)?;
    string(&mut r)?;
    number(&mut r)?;
    let n = number(&mut r)?;
    let mut mapping = Names::new();
    for _ in 0..n {
        let name = string(&mut r)?.to_vec();
        let id = u32::try_from(number(&mut r)?).map_err(invalid)?;
        mapping.insert(id, name);
    }
    Ok(Some(mapping))
}

fn field(out: &mut Vec<u8>, labels: &Option<Names>, id: u32, missing: &str) -> PyResult<()> {
    if let Some(labels) = labels {
        if let Some(word) = labels.get(&id) {
            out.extend(word);
        } else if missing.is_empty() {
            return Err(invalid(format!("unmapped symbol ID {id}")));
        } else {
            out.extend(missing.as_bytes());
        }
    } else {
        write!(out, "{id}")?;
    }
    Ok(())
}

fn weight(w: f32) -> String {
    if w == f32::INFINITY {
        return "Infinity".into();
    }
    if w == f32::NEG_INFINITY {
        return "-Infinity".into();
    }
    if w.is_nan() {
        return "BadNumber".into();
    }
    // iostream defaultfloat at max_digits10: choose notation based on the
    // rounded base-10 exponent, then remove trailing fractional zeroes.
    let exp = format!("{w:.8e}");
    let (mantissa, power) = exp.split_once('e').unwrap();
    let power = power.parse::<i32>().unwrap();
    if !(-4..9).contains(&power) {
        return format!(
            "{}e{power:+03}",
            mantissa.trim_end_matches('0').trim_end_matches('.')
        );
    }
    let decimals = (8 - power) as usize;
    let fixed = format!("{w:.decimals$}");
    if decimals > 0 {
        fixed.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        fixed
    }
}

fn save_names(file: &str, names: &Option<Names>) -> PyResult<()> {
    if !file.is_empty() {
        if let Some(names) = names {
            let mut f = std::io::BufWriter::new(std::fs::File::create(file)?);
            for (id, text) in names {
                f.write_all(text)?;
                writeln!(f, "\t{id}")?;
            }
            f.flush()?;
        }
    }
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fst_print(
    py: Python<'_>,
    fst: &[u8],
    isymbols: &str,
    osymbols: &str,
    ssymbols: &str,
    numeric: bool,
    acceptor: bool,
    show_one: bool,
    missing: &str,
    separator: &str,
    save_input: &str,
    save_output: &str,
) -> PyResult<Py<PyBytes>> {
    let out = py.detach(|| {
        let (fst, embedded) = load_vector(fst)?;
        let isyms = symbols(isymbols, embedded.input)?;
        let osyms = symbols(osymbols, embedded.output)?;
        save_names(save_input, &isyms)?;
        save_names(save_output, &osyms)?;
        let states = symbols(ssymbols, &[])?;
        let (isyms, osyms, states) = if numeric {
            (None, None, None)
        } else {
            (isyms, osyms, states)
        };
        let accept = acceptor
            && fst.states_iter().all(|s| {
                fst.get_trs(s)
                    .is_ok_and(|arcs| arcs.trs().iter().all(|a| a.ilabel == a.olabel))
            });
        let sep = separator
            .as_bytes()
            .first()
            .copied()
            .ok_or_else(|| invalid("empty field separator"))?;
        let mut out = Vec::new();
        let Some(start) = fst.start() else {
            return Ok::<_, PyErr>(out);
        };
        for s in std::iter::once(start).chain(fst.states_iter().filter(|&s| s != start)) {
            let arcs = fst.get_trs(s).map_err(invalid)?;
            for a in arcs.trs() {
                field(&mut out, &states, s, missing)?;
                out.push(sep);
                field(&mut out, &states, a.nextstate, missing)?;
                out.push(sep);
                field(&mut out, &isyms, a.ilabel, missing)?;
                if !accept {
                    out.push(sep);
                    field(&mut out, &osyms, a.olabel, missing)?;
                }
                if show_one || *a.weight.value() != 0. {
                    out.push(sep);
                    out.extend(weight(*a.weight.value()).bytes());
                }
                out.push(b'\n');
            }
            let final_cost = fst.final_weight(s).map_err(invalid)?;
            if final_cost.is_some() || arcs.trs().is_empty() {
                field(&mut out, &states, s, missing)?;
                let w = final_cost.map_or(f32::INFINITY, |w| *w.value());
                if show_one || w != 0. {
                    out.push(sep);
                    out.extend(weight(w).bytes());
                }
                out.push(b'\n');
            }
        }
        Ok(out)
    })?;
    Ok(PyBytes::new(py, &out).unbind())
}

#[pyfunction]
pub(crate) fn fst_project(py: Python<'_>, fst: &[u8], output: bool) -> PyResult<Py<PyBytes>> {
    let result = py.detach(|| {
        let (mut fst, tables) = load_vector(fst)?;
        let table = if output { tables.output } else { tables.input };
        project(
            &mut fst,
            if output {
                ProjectType::ProjectOutput
            } else {
                ProjectType::ProjectInput
            },
        );
        let mut data = save_vector(
            &fst,
            Symbols {
                input: table,
                output: table,
            },
        )?;
        data[58..66].fill(0);
        Ok::<_, PyErr>(data)
    })?;
    Ok(PyBytes::new(py, &result).unbind())
}
