//! Raw nnet3 model arithmetic. Use the same typed component parser as inference,
//! including its validation of the matrix dimensions and component options.
use super::component::{token, Component, Update};
use crate::gmm::{put_size, BinaryModel};
use crate::tdnn::raw::{binary_vector, info, ReluStats};
use crate::tdnn::Affine;
use crate::train_graph_model::invalid;
use pyo3::{prelude::*, types::PyBytes};
use std::io::Write;

type ComponentInfo = (String, usize, usize, usize, String);

struct Field {
    name: String,
    value: Vec<u8>,
}

struct NamedComponent {
    name: String,
    kind: String,
    value: Component,
    update: Update,
    fields: Vec<Field>,
    stats: ReluStats,
}

fn stat_field(tag: &str) -> bool {
    matches!(
        tag,
        "<ValueAvg>"
            | "<DerivAvg>"
            | "<Count>"
            | "<OderivRms>"
            | "<OderivCount>"
            | "<NumDimsProcessed>"
            | "<NumDimsSelfRepaired>"
    )
}

fn int_field(tag: &str) -> bool {
    matches!(
        tag,
        "<Dim>" | "<InputDim>" | "<BlockDim>" | "<RankIn>" | "<RankOut>" | "<UpdatePeriod>"
    )
}

impl NamedComponent {
    fn read(r: &mut BinaryModel<'_>, length: usize) -> PyResult<Self> {
        r.expect(b"<ComponentName> ")?;
        let name = token(r)?.to_owned();
        let mut look = BinaryModel(r.0);
        let kind = token(&mut look)?.trim_matches(['<', '>']).to_owned();
        let mut fields = Vec::new();
        let mut update = Update::default();
        let value = Component::read_fields(r, length, &mut update, |tag, bytes| {
            // Matrix and bias values have already been decoded by Component::read_fields.
            let data = if matches!(tag, "<LinearParams>" | "<BiasParams>") {
                &[]
            } else {
                bytes
            };
            fields.push(Field {
                name: tag.to_owned(),
                value: data.to_vec(),
            });
        })?;
        let mut stats = ReluStats::default();
        for f in &fields {
            let mut field = BinaryModel(&f.value);
            let dim = value.dims().1;
            match f.name.as_str() {
                "<ValueAvg>" => stats.value_sum = binary_vector(&mut field, b"", dim)?,
                "<DerivAvg>" => stats.deriv_sum = binary_vector(&mut field, b"", dim)?,
                "<OderivRms>" => stats.oderiv_sumsq = binary_vector(&mut field, b"", dim)?,
                "<Count>" => stats.count = field.scalar()?,
                "<OderivCount>" => stats.oderiv_count = field.scalar()?,
                "<NumDimsProcessed>" => stats.processed = field.scalar()?,
                "<NumDimsSelfRepaired>" => stats.repaired = field.scalar()?,
                _ => (),
            }
        }
        stats.expand_averages();
        Ok(Self {
            name,
            kind,
            value,
            update,
            fields,
            stats,
        })
    }

    fn write(&self, out: &mut Vec<u8>, binary: bool) -> PyResult<()> {
        write!(out, "<ComponentName> {} <{}> ", self.name, self.kind)?;
        for f in &self.fields {
            let tag = f.name.as_str();
            if stat_field(tag) {
                if tag == "<ValueAvg>" {
                    self.stats.write(out, binary)?;
                }
                continue;
            }
            write!(out, "{tag} ")?;
            match (&self.value, tag) {
                (Component::Affine(w, _), "<LinearParams>") => {
                    if binary {
                        out.extend(b"FM ");
                        put_size(out, w.nrows())?;
                        put_size(out, w.ncols())?;
                        for row in w.row_iter() {
                            for &v in &row {
                                out.extend(v.to_le_bytes());
                            }
                        }
                    } else {
                        write!(out, "[")?;
                        for row in w.row_iter() {
                            writeln!(out)?;
                            for &v in &row {
                                write!(out, " {v}")?;
                            }
                        }
                        writeln!(out, " ]")?;
                    }
                }
                (Component::Affine(_, b), "<BiasParams>") => {
                    if binary {
                        out.extend(b"FV ");
                        put_size(out, b.len())?;
                        for &v in b {
                            out.extend(v.to_le_bytes());
                        }
                    } else {
                        write!(out, "[")?;
                        for &v in b {
                            write!(out, " {v}")?;
                        }
                        writeln!(out, " ]")?;
                    }
                }
                (_, "<LearningRate>") => {
                    if binary {
                        out.push(4);
                        out.extend(self.update.rate.to_le_bytes());
                    } else {
                        write!(out, "{} ", self.update.rate)?;
                    }
                }
                _ if binary => out.extend(&f.value),
                _ if int_field(tag) => write!(out, "{} ", BinaryModel(&f.value).integer()?)?,
                (_, "<IsGradient>" | "<AddLogStddev>") => write!(out, "{} ", f.value[0] as char)?,
                _ => write!(out, "{} ", BinaryModel(&f.value).scalar()?)?,
            }
        }
        write!(out, "</{}> ", self.kind)?;
        if !binary {
            writeln!(out)?;
        }
        Ok(())
    }

    fn info(&self) -> PyResult<String> {
        let mut desc = match &self.value {
            Component::Affine(w, b) => {
                let affine = Affine {
                    weights: w.map(f64::from),
                    bias: b.map(f64::from),
                    learning_rate: self.update.rate.into(),
                };
                let all = info::affine_info(&affine);
                let mut parts: Vec<_> = all.split(", ").map(str::to_owned).collect();
                parts[0] = self.kind.clone();
                if !self.update.trainable {
                    let (_, rms) = all.split_once(", linear-params-rms=").unwrap();
                    let (_, bias) = all.split_once(", bias-{mean,stddev}=").unwrap();
                    return Ok(format!("{}, input-dim={}, output-dim={}, linear-params-rms={}, bias-{{mean,stddev}}={bias}",
                        self.kind, w.ncols(), w.nrows(), rms.split(',').next().unwrap()));
                }
                let mut options = Vec::new();
                for (tag, key) in [
                    ("<LearningRateFactor>", "learning-rate-factor"),
                    ("<L2Regularize>", "l2-regularize"),
                    ("<MaxChange>", "max-change"),
                ] {
                    if let Some(v) = self.fields.iter().find(|f| f.name == tag) {
                        options.push(format!(
                            "{key}={}",
                            info::general(BinaryModel(&v.value).scalar()?, 6)
                        ));
                    }
                }
                parts.splice(4..4, options);
                parts.join(", ")
            }
            Component::Normalize { dim, block, target } => {
                let mut text = format!("NormalizeComponent, input-dim={dim}, output-dim={dim}");
                if block != dim {
                    text.push_str(&format!(", block-dim={block}"));
                }
                return Ok(format!("{text}, target-rms={target}, add-log-stddev=false"));
            }
            _ => {
                let dim = self.value.dims().1;
                let mut text = info::relu_info(&self.stats, dim).replacen(
                    "RectifiedLinearComponent",
                    &self.kind,
                    1,
                );
                let pos = format!("{}, dim={dim}", self.kind).len();
                let mut options = String::new();
                for (tag, key) in [
                    ("<BlockDim>", "block-dim"),
                    ("<SelfRepairLowerThreshold>", "self-repair-lower-threshold"),
                    ("<SelfRepairUpperThreshold>", "self-repair-upper-threshold"),
                    ("<SelfRepairScale>", "self-repair-scale"),
                ] {
                    if let Some(f) = self.fields.iter().find(|f| f.name == tag) {
                        let mut r = BinaryModel(&f.value);
                        let value = if int_field(tag) {
                            r.integer()?.to_string()
                        } else {
                            info::general(r.scalar()?, 6)
                        };
                        options.push_str(&format!(", {key}={value}"));
                    }
                }
                text.insert_str(pos, &options);
                return Ok(text);
            }
        };
        for (tag, key) in [
            ("<RankIn>", "rank-in"),
            ("<RankOut>", "rank-out"),
            ("<NumSamplesHistory>", "num-samples-history"),
            ("<UpdatePeriod>", "update-period"),
            ("<Alpha>", "alpha"),
        ] {
            if let Some(f) = self.fields.iter().find(|f| f.name == tag) {
                let mut r = BinaryModel(&f.value);
                let v = if int_field(tag) {
                    r.integer()?.to_string()
                } else {
                    info::general(r.scalar()?, 6)
                };
                desc.push_str(&format!(", {key}={v}"));
            }
        }
        Ok(desc)
    }
}

#[pyclass(name = "_StackedRaw")]
pub(in crate::tdnn) struct StackedRaw {
    #[pyo3(get, set)]
    config: String,
    components: Vec<NamedComponent>,
}

impl StackedRaw {
    fn compatible(&self, other: &Self) -> PyResult<()> {
        if self.components.len() != other.components.len()
            || self.components.iter().zip(&other.components).any(|(a, b)| {
                a.kind != b.kind || a.name != b.name || a.value.dims() != b.value.dims()
            })
        {
            return Err(invalid("incompatible neural network component layout"));
        }
        Ok(())
    }
}

#[pymethods]
impl StackedRaw {
    #[new]
    fn new(data: &[u8]) -> PyResult<Self> {
        let mut r = BinaryModel(data);
        r.expect(b"\0B<Nnet3> ")?;
        let stop =
            r.0.windows(2)
                .position(|w| w == b"\n\n")
                .ok_or_else(|| invalid("missing nnet3 config"))?;
        let config = std::str::from_utf8(r.take(stop + 2)?)
            .map_err(invalid)?
            .trim()
            .to_owned();
        r.expect(b"<NumComponents> ")?;
        let components = (0..r.size()?)
            .map(|_| NamedComponent::read(&mut r, data.len()))
            .collect::<PyResult<_>>()?;
        r.expect(b"</Nnet3> ")?;
        if !r.0.iter().all(u8::is_ascii_whitespace) {
            return Err(invalid("trailing raw model data"));
        }
        Ok(Self { config, components })
    }

    fn _scale(&mut self, scale: f32) {
        for c in &mut self.components {
            if let Component::Affine(w, b) = &mut c.value {
                if c.update.trainable {
                    *w *= scale;
                    *b *= scale;
                }
            }
            c.stats.scale(scale.into());
        }
    }

    fn _set_learning_rate(&mut self, rate: f32) {
        for c in &mut self.components {
            if c.update.trainable {
                c.update.rate = rate * c.update.factor;
            }
        }
    }

    fn _add_model(&mut self, other: &Self, weight: f32) -> PyResult<()> {
        self.compatible(other)?;
        for (c, d) in self.components.iter_mut().zip(&other.components) {
            if let (Component::Affine(w, b), Component::Affine(other_w, other_b)) =
                (&mut c.value, &d.value)
            {
                if c.update.trainable {
                    for (dest, src) in w
                        .iter_mut()
                        .chain(b.iter_mut())
                        .zip(other_w.iter().chain(other_b))
                    {
                        *dest = weight.mul_add(*src, *dest);
                    }
                }
            }
            c.stats.add(&d.stats, weight.into());
        }
        Ok(())
    }

    fn progress(&self, other: &Self) -> PyResult<Vec<(String, f64, f64, f64)>> {
        self.compatible(other)?;
        let mut rows = Vec::new();
        for (a, b) in self.components.iter().zip(&other.components) {
            if !a.update.trainable {
                continue;
            }
            if let (Component::Affine(w, bias), Component::Affine(v, other_bias)) =
                (&a.value, &b.value)
            {
                let (mut diff, mut old, mut new) = (0., 0., 0.);
                for (&x, &y) in w.iter().chain(bias).zip(v.iter().chain(other_bias)) {
                    diff += f64::from(x - y).powi(2);
                    old += f64::from(x).powi(2);
                    new += f64::from(y).powi(2);
                }
                rows.push((
                    a.name.clone(),
                    diff.sqrt(),
                    new.sqrt(),
                    diff.sqrt() / old.sqrt(),
                ));
            }
        }
        Ok(rows)
    }

    fn component_info(&self) -> PyResult<Vec<ComponentInfo>> {
        self.components
            .iter()
            .map(|c| {
                let (input, output) = c.value.dims();
                let parameters = if c.update.trainable {
                    (input + 1) * output
                } else {
                    0
                };
                Ok((c.name.clone(), input, output, parameters, c.info()?))
            })
            .collect()
    }

    fn to_bytes<'py>(&self, py: Python<'py>, binary: bool) -> PyResult<Bound<'py, PyBytes>> {
        let mut out = Vec::new();
        if binary {
            out.extend(b"\0B");
        }
        write!(&mut out, "<Nnet3> \n{}\n\n<NumComponents> ", self.config)?;
        if binary {
            put_size(&mut out, self.components.len())?;
        } else {
            writeln!(&mut out, "{}", self.components.len())?;
        }
        for c in &self.components {
            c.write(&mut out, binary)?;
        }
        out.extend(b"</Nnet3> ");
        Ok(PyBytes::new(py, &out))
    }
}
