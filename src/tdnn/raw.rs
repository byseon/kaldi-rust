//! Kaldi nnet3 raw model layout and ReLU accumulator serialization.
//! Source attributions are listed in licenses/Kaldi-port-notices.txt.
use super::*;
use crate::gmm::BinaryModel;

pub(super) mod info;

struct Node {
    name: String,
    component: String,
}

impl Node {
    fn new(name: &str, component: &str) -> Self {
        Self {
            name: name.to_owned(),
            component: component.to_owned(),
        }
    }

    fn write(&self, out: &mut impl Write, input: &str) -> io::Result<()> {
        writeln!(
            out,
            "component-node name={} component={} input={input}",
            self.name, self.component
        )
    }

    fn parse(line: Option<&str>) -> Result<(Self, &str), String> {
        let (node, rest) = line
            .and_then(|s| s.strip_prefix("component-node name="))
            .and_then(|s| s.split_once(" component="))
            .ok_or("invalid nnet3 component node")?;
        let (component, input) = rest
            .split_once(" input=")
            .ok_or("invalid component input")?;
        if !identifier(node) || !identifier(component) {
            return Err("invalid nnet3 node or component name".into());
        }
        Ok((Self::new(node, component), input))
    }
}

fn identifier(s: &str) -> bool {
    s.as_bytes()
        .first()
        .is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_')
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

pub(super) struct Layout {
    hidden: Node,
    relu: Node,
    logits: Node,
}

impl Layout {
    pub(super) fn rename_node(
        &mut self,
        output: &mut String,
        old: &str,
        new: &str,
    ) -> Result<(), String> {
        let mut names = [
            &mut self.hidden.name,
            &mut self.relu.name,
            &mut self.logits.name,
            output,
        ];
        if !identifier(new) || new == "input" || names.iter().any(|n| n.as_str() == new) {
            return Err(format!("invalid or duplicate node name: {new}"));
        }
        let name = names
            .iter_mut()
            .find(|n| n.as_str() == old)
            .ok_or_else(|| format!("expected a component or output node, got {old}"))?;
        **name = new.to_owned();
        Ok(())
    }
}

/// Kaldi keeps double-precision sums in memory and writes float32 averages.
#[derive(Default)]
pub(super) struct ReluStats {
    pub(super) value_sum: Vec<f64>,
    pub(super) deriv_sum: Vec<f64>,
    pub(super) count: f64,
    pub(super) oderiv_sumsq: Vec<f64>,
    pub(super) oderiv_count: f64,
    pub(super) repaired: f64,
    pub(super) processed: f64,
}

impl ReluStats {
    pub(super) fn expand_averages(&mut self) {
        for v in self.value_sum.iter_mut().chain(&mut self.deriv_sum) {
            *v *= self.count;
        }
        for v in &mut self.oderiv_sumsq {
            *v = *v * *v * self.oderiv_count;
        }
    }

    pub(super) fn scale(&mut self, factor: f64) {
        for v in self
            .value_sum
            .iter_mut()
            .chain(&mut self.deriv_sum)
            .chain(&mut self.oderiv_sumsq)
        {
            *v *= factor;
        }
        self.count *= factor;
        self.oderiv_count *= factor;
        self.repaired *= factor;
        self.processed *= factor;
    }

    pub(super) fn add(&mut self, other: &Self, weight: f64) {
        for (dst, src) in [
            (&mut self.value_sum, &other.value_sum),
            (&mut self.deriv_sum, &other.deriv_sum),
            (&mut self.oderiv_sumsq, &other.oderiv_sumsq),
        ] {
            if dst.is_empty() {
                dst.resize(src.len(), 0.);
            }
            for (a, b) in dst.iter_mut().zip(src) {
                *a += weight * b;
            }
        }
        self.count += weight * other.count;
        self.oderiv_count += weight * other.oderiv_count;
        self.repaired += weight * other.repaired;
        self.processed += weight * other.processed;
    }

    pub(super) fn write<W: Write>(&self, out: &mut W, binary: bool) -> io::Result<()> {
        let vector =
            |out: &mut W, name: &str, sums: &[f64], count: f64, rms: bool| -> io::Result<()> {
                let scale = if count == 0. {
                    1.
                } else {
                    count.recip() as f32
                };
                let values = sums.iter().map(|&sum| {
                    let avg = sum as f32 * scale;
                    if rms {
                        avg.max(0.).sqrt()
                    } else {
                        avg
                    }
                });
                write!(out, "{name} ")?;
                if binary {
                    out.write_all(b"FV ")?;
                    binary_int(out, sums.len())?;
                    for value in values {
                        binary_scalar(out, f64::from(value))?;
                    }
                } else {
                    write!(out, "[")?;
                    for value in values {
                        write!(out, " {value}")?;
                    }
                    writeln!(out, " ]")?;
                }
                Ok(())
            };
        let scalar = |out: &mut W, name: &str, value: f64| -> io::Result<()> {
            write!(out, "{name} ")?;
            if binary {
                out.write_all(&[8])?;
                out.write_all(&value.to_le_bytes())
            } else {
                write!(out, "{value} ")
            }
        };
        vector(out, "<ValueAvg>", &self.value_sum, self.count, false)?;
        vector(out, "<DerivAvg>", &self.deriv_sum, self.count, false)?;
        scalar(out, "<Count>", self.count)?;
        vector(
            out,
            "<OderivRms>",
            &self.oderiv_sumsq,
            self.oderiv_count,
            true,
        )?;
        scalar(out, "<OderivCount>", self.oderiv_count)?;
        scalar(out, "<NumDimsSelfRepaired>", self.repaired)?;
        scalar(out, "<NumDimsProcessed>", self.processed)
    }
}

impl Default for Layout {
    fn default() -> Self {
        Self {
            hidden: Node::new("affine", "splice-affine"),
            relu: Node::new("relu", "nonlin"),
            logits: Node::new("logits", "out-affine"),
        }
    }
}

fn descriptor(offsets: &[i32]) -> String {
    let mut terms = String::new();
    for &offset in offsets {
        if !terms.is_empty() {
            terms.push_str(", ");
        }
        if offset == 0 {
            terms.push_str("input");
        } else {
            write!(terms, "Offset(input, {offset})").unwrap();
        }
    }
    if offsets.len() == 1 {
        terms
    } else {
        format!("Append({terms})")
    }
}

fn parse_descriptor(s: &str) -> Result<Vec<i32>, String> {
    let text: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    let mut tail = text
        .strip_prefix("Append(")
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(&text);
    let mut offsets = Vec::new();
    loop {
        if let Some(rem) = tail.strip_prefix("input") {
            offsets.push(0);
            tail = rem;
        } else if let Some((offset, rem)) = tail
            .strip_prefix("Offset(input,")
            .and_then(|s| s.split_once(')'))
        {
            offsets.push(offset.parse().map_err(|_| "invalid input offset")?);
            tail = rem;
        } else {
            return Err("unsupported TDNN input descriptor".into());
        }
        if tail.is_empty() {
            break;
        }
        tail = tail
            .strip_prefix(',')
            .ok_or("invalid TDNN input descriptor")?;
    }
    // Enforce the same constraints as the writer (Append for multiple terms).
    if offsets.len() > 1 && !text.starts_with("Append(") {
        return Err("multiple input terms require Append".into());
    }
    Ok(offsets)
}

fn write_affine(out: &mut impl Write, name: &str, layer: &Affine) -> io::Result<()> {
    writeln!(
        out,
        "<ComponentName> {name} <AffineComponent> <LearningRate> {} <LinearParams> [",
        layer.learning_rate
    )?;
    for row in layer.weights.row_iter() {
        for weight in row.iter() {
            write!(out, " {weight}")?;
        }
        writeln!(out)?;
    }
    write!(out, "]\n<BiasParams> [")?;
    for bias in layer.bias.iter() {
        write!(out, " {bias}")?;
    }
    writeln!(out, " ]\n</AffineComponent>")
}

// The reader is restricted to the named architecture emitted by save_raw,
// including the order of the offsets that defines each hidden weight column.
struct Reader<'a>(&'a str);

impl<'a> Reader<'a> {
    fn expect(&mut self, tokens: &str) -> Result<(), String> {
        for expected in tokens.split_whitespace() {
            let tail = self.0.trim_start();
            let end = tail.find(char::is_whitespace).unwrap_or(tail.len());
            if &tail[..end] != expected {
                return Err(format!("expected {expected} in TDNN model"));
            }
            self.0 = &tail[end..];
        }
        Ok(())
    }

    fn number<T: std::str::FromStr>(&mut self) -> Result<T, String> {
        let tail = self.0.trim_start();
        let end = tail.find(char::is_whitespace).unwrap_or(tail.len());
        self.0 = &tail[end..];
        tail[..end]
            .parse()
            .map_err(|_| "invalid TDNN numeric field".into())
    }

    fn array(&mut self) -> Result<&'a str, String> {
        let (array, rest) = self
            .0
            .trim_start()
            .strip_prefix('[')
            .and_then(|s| s.split_once(']'))
            .ok_or("invalid TDNN matrix or vector")?;
        self.0 = rest;
        Ok(array.trim())
    }

    fn stat_vector(&mut self, tag: &str, dim: usize) -> Result<Vec<f64>, String> {
        self.expect(tag)?;
        let values = Self::values(self.array()?)?;
        if !values.is_empty() && values.len() != dim {
            return Err("invalid ReLU statistics dimension".into());
        }
        Ok(values)
    }

    fn stat_scalar(&mut self, tag: &str) -> Result<f64, String> {
        self.expect(tag)?;
        let value = self.number::<f64>()?;
        if !value.is_finite() {
            return Err("non-finite ReLU statistic".into());
        }
        Ok(value)
    }

    fn values(line: &str) -> Result<Vec<f64>, String> {
        line.split_whitespace()
            .map(|s| {
                s.parse::<f64>()
                    .ok()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| "non-finite or invalid TDNN parameter".into())
            })
            .collect()
    }

    fn affine(&mut self, name: &str, input_dim: usize) -> Result<Affine, String> {
        self.expect("<ComponentName>")?;
        self.expect(name)?;
        self.expect("<AffineComponent> <LearningRate>")?;
        let learning_rate = self.number::<f64>()?;
        if !learning_rate.is_finite() || learning_rate < 0.0 {
            return Err("invalid affine learning rate".into());
        }
        self.expect("<LinearParams>")?;
        let matrix = self.array()?;
        let mut weights = Vec::new();
        let rows = matrix.lines().count();
        if rows == 0 || rows > i32::MAX as usize {
            return Err(format!("invalid output dimension of {name}"));
        }
        for line in matrix.lines() {
            let row = Self::values(line)?;
            if row.len() != input_dim {
                return Err(format!("wrong weight row width in {name}"));
            }
            weights.extend(row);
        }
        self.expect("<BiasParams>")?;
        let biases = Self::values(self.array()?)?;
        if biases.len() != rows {
            return Err(format!("bias dimension does not match weights in {name}"));
        }
        self.expect("</AffineComponent>")?;
        Ok(Affine {
            weights: DMatrix::from_row_slice(rows, input_dim, &weights),
            bias: DVector::from_vec(biases),
            learning_rate,
        })
    }
}

impl ChainTdnn {
    pub(super) fn save_raw(&self, path: &Path, binary: bool) -> io::Result<()> {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let tmp = tempfile::NamedTempFile::new_in(dir)?;
        let mut out = BufWriter::new(tmp.as_file());
        self.write_raw(&mut out, binary)?;
        out.flush()?;
        drop(out);
        tmp.persist(path)?;
        Ok(())
    }

    pub(super) fn write_raw(&self, out: &mut impl Write, binary: bool) -> io::Result<()> {
        if binary {
            out.write_all(b"\0B")?;
        }
        // ReadToken consumes the space; Nnet::Read then consumes the newline.
        writeln!(
            out,
            "<Nnet3> \ninput-node name=input dim={}",
            self.input_dim
        )?;
        self.layout.hidden.write(out, &descriptor(&self.offsets))?;
        self.layout.relu.write(out, &self.layout.hidden.name)?;
        self.layout.logits.write(out, &self.layout.relu.name)?;
        writeln!(
            out,
            "output-node name={} input={} objective=linear\n",
            self.output_name, self.layout.logits.name
        )?;
        if binary {
            self.binary_components(out)?;
        } else {
            writeln!(out, "<NumComponents> 3")?;
            write_affine(out, &self.layout.hidden.component, &self.hidden)?;
            write!(
                out,
                "<ComponentName> {} <RectifiedLinearComponent> <Dim> {} ",
                self.layout.relu.component,
                self.hidden_dim()
            )?;
            self.relu_stats.write(out, false)?;
            writeln!(out, "</RectifiedLinearComponent>")?;
            write_affine(out, &self.layout.logits.component, &self.output)?;
            writeln!(out, "</Nnet3>")?;
        }
        Ok(())
    }

    pub(super) fn parse(raw: &str) -> Result<Self, String> {
        let (nodes, components) = raw
            .split_once("<NumComponents>")
            .ok_or("expected nnet3 text model")?;
        let (input_dim, offsets, width, output_name, layout) = parse_nodes(nodes)?;
        let mut reader = Reader(components);
        reader.expect("3")?;
        let hidden = reader.affine(&layout.hidden.component, width)?;
        reader.expect(&format!(
            "<ComponentName> {} <RectifiedLinearComponent> <Dim>",
            layout.relu.component
        ))?;
        if reader.number::<usize>()? != hidden.bias.len() {
            return Err("ReLU dimension does not match hidden affine output".into());
        }
        let dim = hidden.bias.len();
        let mut relu_stats = ReluStats {
            value_sum: reader.stat_vector("<ValueAvg>", dim)?,
            deriv_sum: reader.stat_vector("<DerivAvg>", dim)?,
            count: reader.stat_scalar("<Count>")?,
            ..Default::default()
        };
        if reader.0.trim_start().starts_with("<OderivRms>") {
            relu_stats.oderiv_sumsq = reader.stat_vector("<OderivRms>", dim)?;
            relu_stats.oderiv_count = reader.stat_scalar("<OderivCount>")?;
        }
        if reader.0.trim_start().starts_with("<NumDimsSelfRepaired>") {
            relu_stats.repaired = reader.stat_scalar("<NumDimsSelfRepaired>")?;
        }
        if reader.0.trim_start().starts_with("<NumDimsProcessed>") {
            relu_stats.processed = reader.stat_scalar("<NumDimsProcessed>")?;
        }
        relu_stats.expand_averages();
        reader.expect("</RectifiedLinearComponent>")?;
        let output = reader.affine(&layout.logits.component, hidden.bias.len())?;
        reader.expect("</Nnet3>")?;
        if !reader.0.trim().is_empty() {
            return Err("trailing data after </Nnet3>".into());
        }
        Ok(Self {
            input_dim,
            offsets,
            output_name,
            layout,
            relu_stats,
            hidden,
            output,
            gpu: None,
        })
    }
}

fn parse_nodes(nodes: &str) -> Result<(usize, Vec<i32>, usize, String, Layout), String> {
    let mut lines = nodes.lines().map(str::trim).filter(|s| !s.is_empty());
    if lines.next() != Some("<Nnet3>") {
        return Err("expected nnet3 text model".into());
    }
    let input_dim = lines
        .next()
        .and_then(|s| s.strip_prefix("input-node name=input dim="))
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|n| (1..=i32::MAX as usize).contains(n))
        .ok_or("invalid TDNN input dimension")?;
    let (hidden, splice) = Node::parse(lines.next())?;
    let (relu, hidden_src) = Node::parse(lines.next())?;
    let (logits, relu_src) = Node::parse(lines.next())?;
    let offsets = parse_descriptor(splice)?;
    if hidden_src != hidden.name || relu_src != relu.name {
        return Err("expected a serial affine-ReLU-affine network".into());
    }
    let (name, src) = lines
        .next()
        .and_then(|s| s.strip_prefix("output-node name="))
        .and_then(|s| s.strip_suffix(" objective=linear"))
        .and_then(|s| s.split_once(" input="))
        .ok_or("invalid nnet3 output node")?;
    if !identifier(name) || src != logits.name {
        return Err("unsupported TDNN output node".into());
    }
    let output_name = name.to_owned();
    let layout = Layout {
        hidden,
        relu,
        logits,
    };
    if lines.next().is_some() {
        return Err("unsupported TDNN node topology".into());
    }
    let width = input_dim
        .checked_mul(offsets.len())
        .filter(|&w| w <= i32::MAX as usize)
        .ok_or("invalid spliced dimension")?;
    Ok((input_dim, offsets, width, output_name, layout))
}

fn binary_scalar(out: &mut impl Write, value: f64) -> io::Result<()> {
    let value = value as f32;
    if !value.is_finite() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "nnet3 parameter is outside float32 range",
        ));
    }
    out.write_all(&value.to_le_bytes())
}

fn binary_int(out: &mut impl Write, n: usize) -> io::Result<()> {
    out.write_all(&[4])?;
    out.write_all(&(n as i32).to_le_bytes())
}

fn write_binary_affine(out: &mut impl Write, name: &str, layer: &Affine) -> io::Result<()> {
    write!(
        out,
        "<ComponentName> {name} <AffineComponent> <LearningRate> "
    )?;
    out.write_all(&[4])?;
    binary_scalar(out, layer.learning_rate)?;
    out.write_all(b"<LinearParams> FM ")?;
    binary_int(out, layer.weights.nrows())?;
    binary_int(out, layer.weights.ncols())?;
    for row in layer.weights.row_iter() {
        for &v in row.iter() {
            binary_scalar(out, v)?;
        }
    }
    out.write_all(b"<BiasParams> FV ")?;
    binary_int(out, layer.bias.len())?;
    for &v in layer.bias.iter() {
        binary_scalar(out, v)?;
    }
    out.write_all(b"</AffineComponent> ")
}

fn read_binary_affine(input: &mut BinaryModel, name: &str, width: usize) -> PyResult<Affine> {
    input.expect(format!("<ComponentName> {name} <AffineComponent> <LearningRate> ").as_bytes())?;
    let learning_rate = input.scalar()?;
    input.expect(b"<LinearParams> ")?;
    let rows = input.dense(true)?;
    input.expect(b"<BiasParams> ")?;
    let bias = input.dense(false)?.remove(0);
    input.expect(b"</AffineComponent> ")?;
    if !learning_rate.is_finite()
        || learning_rate < 0.0
        || rows.len() != bias.len()
        || rows[0].len() != width
        || !rows.iter().flatten().chain(&bias).all(|x| x.is_finite())
    {
        return Err(PyValueError::new_err("invalid nnet3 affine parameters"));
    }
    Ok(Affine {
        weights: DMatrix::from_fn(rows.len(), width, |r, c| rows[r][c]),
        bias: DVector::from_vec(bias),
        learning_rate,
    })
}

pub(super) fn binary_vector(input: &mut BinaryModel, tag: &[u8], dim: usize) -> PyResult<Vec<f64>> {
    input.expect(tag)?;
    let width = match input.take(3)? {
        b"FV " => 4,
        b"DV " => 8,
        _ => return Err(PyValueError::new_err("invalid nnet3 statistic vector")),
    };
    let n = input.size()?;
    if n != 0 && n != dim {
        return Err(PyValueError::new_err("invalid nnet3 vector dimension"));
    }
    input
        .take(n * width)?
        .chunks_exact(width)
        .map(|v| {
            let value = if width == 4 {
                f64::from(f32::from_le_bytes(v.try_into().unwrap()))
            } else {
                f64::from_le_bytes(v.try_into().unwrap())
            };
            if !value.is_finite() {
                return Err(PyValueError::new_err("non-finite nnet3 vector element"));
            }
            Ok(value)
        })
        .collect()
}

fn binary_stat_scalar(input: &mut BinaryModel, tag: &[u8]) -> PyResult<f64> {
    input.expect(tag)?;
    let value = input.scalar()?;
    if !value.is_finite() {
        return Err(PyValueError::new_err("non-finite ReLU statistic"));
    }
    Ok(value)
}

impl ChainTdnn {
    fn binary_components(&self, out: &mut impl Write) -> io::Result<()> {
        out.write_all(b"<NumComponents> ")?;
        binary_int(out, 3)?;
        write_binary_affine(out, &self.layout.hidden.component, &self.hidden)?;
        write!(
            out,
            "<ComponentName> {} <RectifiedLinearComponent> <Dim> ",
            self.layout.relu.component
        )?;
        binary_int(out, self.hidden_dim())?;
        self.relu_stats.write(out, true)?;
        out.write_all(b"</RectifiedLinearComponent> ")?;
        write_binary_affine(out, &self.layout.logits.component, &self.output)?;
        out.write_all(b"</Nnet3> ")
    }

    pub(super) fn parse_binary(raw: &[u8]) -> PyResult<Self> {
        let (model, tail) = Self::parse_binary_prefix(raw)?;
        if !tail.iter().all(u8::is_ascii_whitespace) {
            return Err(PyValueError::new_err("trailing binary nnet3 data"));
        }
        Ok(model)
    }

    pub(super) fn parse_binary_prefix(raw: &[u8]) -> PyResult<(Self, &[u8])> {
        let mut input = BinaryModel(raw);
        input.expect(b"\0B")?;
        let n = input
            .0
            .windows(2)
            .position(|s| s == b"\n\n")
            .ok_or_else(|| PyValueError::new_err("missing nnet3 configuration"))?
            + 2;
        let nodes = std::str::from_utf8(input.take(n)?)
            .map_err(|_| PyValueError::new_err("invalid nnet3 configuration text"))?;
        let (input_dim, offsets, width, output_name, layout) =
            parse_nodes(nodes).map_err(PyValueError::new_err)?;
        input.expect(b"<NumComponents> ")?;
        if input.integer()? != 3 {
            return Err(PyValueError::new_err("expected three TDNN components"));
        }
        let hidden = read_binary_affine(&mut input, &layout.hidden.component, width)?;
        input.expect(
            format!(
                "<ComponentName> {} <RectifiedLinearComponent> <Dim> ",
                layout.relu.component
            )
            .as_bytes(),
        )?;
        if input.size()? != hidden.bias.len() {
            return Err(PyValueError::new_err("invalid ReLU dimension"));
        }
        let dim = hidden.bias.len();
        let mut relu_stats = ReluStats {
            value_sum: binary_vector(&mut input, b"<ValueAvg> ", dim)?,
            deriv_sum: binary_vector(&mut input, b"<DerivAvg> ", dim)?,
            count: binary_stat_scalar(&mut input, b"<Count> ")?,
            ..Default::default()
        };
        if input.0.starts_with(b"<OderivRms> ") {
            relu_stats.oderiv_sumsq = binary_vector(&mut input, b"<OderivRms> ", dim)?;
            relu_stats.oderiv_count = binary_stat_scalar(&mut input, b"<OderivCount> ")?;
        }
        if input.0.starts_with(b"<NumDimsSelfRepaired> ") {
            relu_stats.repaired = binary_stat_scalar(&mut input, b"<NumDimsSelfRepaired> ")?;
        }
        if input.0.starts_with(b"<NumDimsProcessed> ") {
            relu_stats.processed = binary_stat_scalar(&mut input, b"<NumDimsProcessed> ")?;
        }
        relu_stats.expand_averages();
        input.expect(b"</RectifiedLinearComponent> ")?;
        let output = read_binary_affine(&mut input, &layout.logits.component, hidden.bias.len())?;
        input.expect(b"</Nnet3> ")?;
        Ok((
            Self {
                input_dim,
                offsets,
                output_name,
                layout,
                relu_stats,
                hidden,
                output,
                gpu: None,
            },
            input.0,
        ))
    }
}
