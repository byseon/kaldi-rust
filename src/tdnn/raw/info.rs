//! Component diagnostics follow Kaldi nnet3/nnet-parse.cc and nnet-component-itf.cc.
//! See licenses/Kaldi-port-notices.txt for the upstream attributions.
use super::{descriptor, Affine, ChainTdnn, ReluStats};
use std::fmt::Write;

// C++ defaultfloat uses significant digits and switches to scientific notation
// below 10^-4 or when the rounded integer part exceeds the requested precision.
pub(in crate::tdnn) fn general(value: f64, digits: usize) -> String {
    if !value.is_finite() {
        return value.to_string().to_ascii_lowercase();
    }
    let scientific = format!("{:.*e}", digits - 1, value);
    let (mantissa, power) = scientific.split_once('e').unwrap();
    let power: i32 = power.parse().unwrap();
    fn trim_decimal(s: &str) -> &str {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.')
        } else {
            s
        }
    }
    if power < -4 || power >= digits as i32 {
        return format!("{}e{power:+03}", trim_decimal(mantissa));
    }
    let places = (digits as i32 - 1 - power) as usize;
    trim_decimal(&format!("{value:.places$}")).to_owned()
}

fn succinct(value: f32) -> String {
    let mag = f64::from(value.abs());
    if (10.0..10000.0).contains(&mag) {
        format!("{value:.0}")
    } else if mag >= 0.995 {
        format!("{value:.1}")
    } else if mag >= 0.01 {
        format!("{value:.2}")
    } else {
        general(f64::from(value), 1)
    }
}

fn moments(values: &[f32]) -> (f32, f32) {
    let count = values.len() as f32;
    let mean = values.iter().sum::<f32>() / count;
    let square = values.iter().fold(0f32, |s, x| x.mul_add(*x, s)) / count;
    (mean, (square - mean * mean).sqrt())
}

fn summarize(mut values: Vec<f32>) -> String {
    if values.len() < 10 {
        return format!(
            "[ {} ]",
            values
                .into_iter()
                .map(succinct)
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    let (mean, stddev) = moments(&values);
    values.sort_by(f32::total_cmp);
    let percentiles = [0, 1, 2, 5, 10, 20, 50, 80, 90, 95, 98, 99, 100];
    let mut result = "[percentiles(0,1,2,5 10,20,50,80,90 95,98,99,100)=(".to_string();
    for (i, p) in percentiles.iter().enumerate() {
        if i != 0 {
            result.push(if i == 4 || i == 9 { ' ' } else { ',' });
        }
        result.push_str(&succinct(values[(values.len() - 1) * p / 100]));
    }
    write!(
        result,
        "), mean={}, stddev={}]",
        general(f64::from(mean), 3),
        general(f64::from(stddev), 3)
    )
    .unwrap();
    result
}

pub(in crate::tdnn) fn affine_info(layer: &Affine) -> String {
    let (rows, cols) = layer.weights.shape();
    let mut row_norms = Vec::with_capacity(rows);
    let mut col_squares = vec![0f32; cols];
    let mut all_squares = 0f32;
    for row in layer.weights.row_iter() {
        let mut square = 0f32;
        for (&v, col) in row.iter().zip(&mut col_squares) {
            let x = v as f32;
            square = x.mul_add(x, square);
            *col = x.mul_add(x, *col);
        }
        all_squares += square;
        row_norms.push(square.sqrt());
    }
    let rms = (all_squares / (rows * cols) as f32).sqrt();
    let col_norms = col_squares.into_iter().map(f32::sqrt).collect();
    let (mean, stddev) = moments(&layer.bias.iter().map(|&b| b as f32).collect::<Vec<_>>());
    format!("AffineComponent, input-dim={cols}, output-dim={rows}, learning-rate={}, linear-params-rms={}, linear-params-row-norms={}, linear-params-col-norms={}, bias-{{mean,stddev}}={},{}",
            general(layer.learning_rate, 6), general(f64::from(rms), 4), summarize(row_norms), summarize(col_norms),
            general(f64::from(mean), 4), general(f64::from(stddev), 4))
}

pub(in crate::tdnn) fn relu_info(stats: &ReluStats, dim: usize) -> String {
    let mut result = format!("RectifiedLinearComponent, dim={dim}");
    if stats.count > 0.0 && stats.value_sum.len() == dim {
        let repaired = if stats.processed > 0. {
            stats.repaired / stats.processed
        } else {
            0.
        };
        let inv = stats.count.recip() as f32;
        let avg = stats.value_sum.iter().map(|&x| x as f32 * inv).collect();
        write!(
            result,
            ", count={}, self-repaired-proportion={}, value-avg={}",
            general(stats.count, 3),
            general(repaired, 6),
            summarize(avg)
        )
        .unwrap();
        if stats.deriv_sum.len() == dim {
            let avg = stats
                .deriv_sum
                .iter()
                .map(|x| (x / stats.count) as f32)
                .collect();
            write!(result, ", deriv-avg={}", summarize(avg)).unwrap();
        }
    }
    if stats.oderiv_count > 0.0 && stats.oderiv_sumsq.len() == dim {
        let rms = stats
            .oderiv_sumsq
            .iter()
            .map(|x| (x / stats.oderiv_count).max(0.).sqrt() as f32)
            .collect();
        write!(
            result,
            ", oderiv-rms={}, oderiv-count={}",
            summarize(rms),
            general(stats.oderiv_count, 6)
        )
        .unwrap();
    }
    result
}

impl ChainTdnn {
    pub(in crate::tdnn) fn model_info(&self, priors: Option<&[f32]>) -> String {
        let hidden = self.hidden_dim();
        let pdfs = self.num_pdfs();
        let mut out = String::new();
        if let Some(priors) = priors {
            writeln!(
                out,
                "input-dim: {}\nivector-dim: -1\nnum-pdfs: {pdfs}\nprior-dimension: {}",
                self.input_dim,
                priors.len()
            )
            .unwrap();
            if !priors.is_empty() {
                let sum = priors.iter().sum::<f32>();
                let min = priors.iter().copied().fold(f32::INFINITY, f32::min);
                let max = priors.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                writeln!(
                    out,
                    "prior-sum: {}\nprior-min: {}\nprior-max: {}",
                    general(f64::from(sum), 6),
                    general(f64::from(min), 6),
                    general(f64::from(max), 6)
                )
                .unwrap();
            }
            out.push_str("# Nnet info follows.\n");
        }
        if self.output_name == "output" {
            let left = -i64::from(self.offsets.iter().copied().min().unwrap().min(0));
            let right = self.offsets.iter().copied().max().unwrap().max(0);
            writeln!(out, "left-context: {left}\nright-context: {right}").unwrap();
        }
        let parameters = self.hidden.weights.len() + self.output.weights.len() + hidden + pdfs;
        writeln!(
            out,
            "num-parameters: {parameters}\nmodulus: 1\ninput-node name=input dim={}",
            self.input_dim
        )
        .unwrap();
        let splice = descriptor(&self.offsets);
        let l = &self.layout;
        for (node, input, width, dim) in [
            (&l.hidden, &splice, self.hidden.weights.ncols(), hidden),
            (&l.relu, &l.hidden.name, hidden, hidden),
            (&l.logits, &l.relu.name, hidden, pdfs),
        ] {
            writeln!(out, "component-node name={} component={} input={input} input-dim={width} output-dim={dim}",node.name,node.component).unwrap();
        }
        writeln!(
            out,
            "output-node name={} input={} dim={pdfs} objective=linear",
            self.output_name, l.logits.name
        )
        .unwrap();
        for (name, info) in [
            (&l.hidden.component, affine_info(&self.hidden)),
            (&l.relu.component, relu_info(&self.relu_stats, hidden)),
            (&l.logits.component, affine_info(&self.output)),
        ] {
            writeln!(out, "component name={name} type={info}").unwrap();
        }
        out
    }
}
