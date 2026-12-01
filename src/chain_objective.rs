//! CPU lattice-free MMI on epsilon-free graphs with one acoustic pdf per arc.
//! Weights and scores are natural logarithms; `-inf` denotes zero mass.

mod scaled;

const ZERO: f64 = f64::NEG_INFINITY;
const NO_PATH: &str = "no finite-weight path through the graph for these frames";

type ArcInput = (usize, usize, usize, f64);

struct Arc {
    src: usize,
    dst: usize,
    weight: f64,
}

struct WeightedGraph {
    // Group parallel and competing transitions by the acoustic score they use.
    // An aligned numerator can visit only the arcs matching its observed pdf.
    by_pdf: Vec<Vec<Arc>>,
    initial: Vec<f64>,
    finals: Vec<f64>,
    log_leak: f64,
    probabilities: Option<scaled::ProbabilityGraph>,
}

enum Topology {
    Weighted(WeightedGraph),
    Linear(Vec<usize>),
    Layered(LayeredGraph),
}

// A chain-supervision FST is already unrolled in time: each state belongs to
// one frame boundary. Its numerator needs only one alpha and beta per state,
// including when several minibatch sequences are concatenated in a single FST.
struct LayeredGraph {
    // Edges appear in increasing source time with their frame-major score index.
    arcs: Vec<(usize, usize, usize, f64)>,
    initial: Vec<f64>,
    finals: Vec<f64>,
    frames: usize,
}

impl LayeredGraph {
    fn forward_backward(&self, scores: &[f64], frames: usize) -> Result<(f64, Vec<f64>), String> {
        if frames != self.frames {
            return Err("time-synchronous supervision length differs from frame count".into());
        }
        let mut alpha = self.initial.clone();
        for &(src, dst, index, weight) in &self.arcs {
            alpha[dst] = logadd(alpha[dst], alpha[src] + (weight + scores[index]));
        }
        let z = finite_mass(logdot(&alpha, &self.finals))?;
        let mut beta = self.finals.clone();
        let mut occ = vec![0.0; scores.len()];
        for &(src, dst, index, weight) in self.arcs.iter().rev() {
            let continuation = beta[dst] + (weight + scores[index]);
            beta[src] = logadd(beta[src], continuation);
            occ[index] += (alpha[src] + continuation - z).exp();
        }
        Ok((z, occ))
    }
}

pub(crate) struct ChainGraph {
    num_pdfs: usize,
    kaldi_score_limits: bool,
    topology: Topology,
}

fn valid_weight(w: f64) -> bool {
    w.is_finite() || w == ZERO
}

fn logadd(x: f64, y: f64) -> f64 {
    if x == ZERO {
        return y;
    }
    if y == ZERO {
        return x;
    }
    x.max(y) + (-(x - y).abs()).exp().ln_1p()
}

fn logdot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(ZERO, |z, (x, y)| logadd(z, x + y))
}

fn finite_mass(z: f64) -> Result<f64, String> {
    if z == ZERO {
        Err(NO_PATH.into())
    } else if !z.is_finite() {
        Err("graph log likelihood exceeds the finite numeric range".into())
    } else {
        Ok(z)
    }
}

impl WeightedGraph {
    fn new(
        states: usize,
        pdfs: usize,
        arcs: Vec<ArcInput>,
        initial: Vec<f64>,
        finals: Vec<f64>,
    ) -> Result<Self, String> {
        if states == 0 || pdfs == 0 || initial.len() != states || finals.len() != states {
            return Err("invalid graph dimensions or state weight vector length".into());
        }
        if !initial.iter().chain(&finals).copied().all(valid_weight)
            || !initial.iter().any(|v| v.is_finite())
            || !finals.iter().any(|v| v.is_finite())
        {
            return Err("invalid graph initial or final weights".into());
        }
        let mut by_pdf: Vec<Vec<Arc>> = (0..pdfs).map(|_| Vec::new()).collect();
        for (src, dst, pdf, weight) in arcs {
            if src >= states || dst >= states || pdf >= pdfs || !valid_weight(weight) {
                return Err("invalid graph arc state, pdf or log weight".into());
            }
            if weight != ZERO {
                by_pdf[pdf].push(Arc { src, dst, weight });
            }
        }
        Ok(Self {
            by_pdf,
            initial,
            finals,
            log_leak: ZERO,
            probabilities: None,
        })
    }

    // Kaldi's DenominatorGraph::SetInitialProbs averages 100 successive state
    // occupancies. The FST final weights account for mass lost at each step;
    // training chunks themselves may end at any state with unit weight.
    fn kaldi_initial(&self, start: usize, fst_finals: &[f64]) -> Result<Vec<f64>, String> {
        let states = self.initial.len();
        if fst_finals.len() != states || !fst_finals.iter().copied().all(valid_weight) {
            return Err("invalid denominator FST final weights".into());
        }
        // OpenFst stores tropical costs in BaseFloat. Kaldi evaluates the
        // exponential at that precision before accumulating the row in f64.
        let mut row_mass: Vec<_> = fst_finals
            .iter()
            .map(|&w| f64::from((w as f32).exp()))
            .collect();
        let probs: Vec<_> = self
            .by_pdf
            .iter()
            .flatten()
            .map(|a| {
                let p = f64::from((a.weight as f32).exp());
                row_mass[a.src] += p;
                (a.src, a.dst, p)
            })
            .collect();
        if row_mass.iter().any(|&sum| sum <= 0.0 || !sum.is_finite()) {
            return Err("denominator state has no finite positive outgoing or final mass".into());
        }
        let inv_row: Vec<_> = row_mass.iter().map(|p| p.recip()).collect();
        let mut current = vec![0.0; states];
        current[start] = 1.0;
        let mut next = vec![0.0; states];
        let mut summed = vec![0.0; states];
        for _ in 0..100 {
            for (sum, &p) in summed.iter_mut().zip(&current) {
                *sum += 0.01 * p;
            }
            next.fill(0.0);
            for &(src, dst, prob) in &probs {
                next[dst] += (current[src] * inv_row[src]) * prob;
            }
            let total = next.iter().sum::<f64>();
            if total <= 0.0 || !total.is_finite() {
                return Err(
                    "denominator HMM lost all state probability during initialization".into(),
                );
            }
            let inv_total = total.recip();
            for p in &mut next {
                *p *= inv_total;
            }
            std::mem::swap(&mut current, &mut next);
        }
        Ok(summed
            .into_iter()
            .map(|p| f64::from(p as f32).ln())
            .collect())
    }

    // A leaky HMM adds one optional restart distributed like the initial state
    // at *each* boundary, including both endpoints. This is a rank-one update.
    fn forward_restart(&self, alpha: &mut [f64]) {
        if self.log_leak != ZERO {
            let restart = self.log_leak + alpha.iter().copied().fold(ZERO, logadd);
            for (a, p) in alpha.iter_mut().zip(&self.initial) {
                *a = logadd(*a, restart + p);
            }
        }
    }

    fn backward_restart(&self, beta: &mut [f64]) {
        if self.log_leak != ZERO {
            let restart = self.log_leak + logdot(&self.initial, beta);
            for b in beta {
                *b = logadd(*b, restart);
            }
        }
    }

    fn alignment_log_mass(&self, labels: &[usize]) -> Result<f64, String> {
        let mut current = self.initial.clone();
        let mut next = vec![ZERO; current.len()];
        for &pdf in labels {
            next.fill(ZERO);
            for arc in &self.by_pdf[pdf] {
                next[arc.dst] = logadd(next[arc.dst], current[arc.src] + arc.weight);
            }
            std::mem::swap(&mut current, &mut next);
        }
        finite_mass(logdot(&current, &self.finals))
    }

    fn forward_backward(&self, scores: &[f64], frames: usize) -> Result<(f64, Vec<f64>), String> {
        let states = self.initial.len();
        let pdfs = self.by_pdf.len();
        let chart_size = frames
            .checked_add(1)
            .and_then(|n| n.checked_mul(states))
            .ok_or("graph forward chart size overflow")?;
        let mut alpha = vec![ZERO; chart_size];
        let mut scales = Vec::with_capacity(frames);
        alpha[..states].copy_from_slice(&self.initial);
        self.forward_restart(&mut alpha[..states]);
        for (t, row) in scores.chunks_exact(pdfs).enumerate() {
            let (history, tail) = alpha.split_at_mut((t + 1) * states);
            let prev = &history[t * states..];
            let next = &mut tail[..states];
            for (&score, arcs) in row.iter().zip(&self.by_pdf) {
                if score == ZERO {
                    continue;
                }
                for a in arcs {
                    next[a.dst] = logadd(next[a.dst], prev[a.src] + (score + a.weight));
                }
            }
            self.forward_restart(next);
            let scale = finite_mass(next.iter().copied().fold(ZERO, f64::max))?;
            for a in next {
                *a -= scale;
            }
            scales.push(scale);
        }
        let residual = finite_mass(logdot(&alpha[frames * states..], &self.finals))?;
        let z = finite_mass(scales.iter().sum::<f64>() + residual)?;
        let mut beta: Vec<_> = self.finals.iter().map(|b| b - residual).collect();
        let mut prev_beta = vec![ZERO; states];
        let mut occ = vec![0.0; scores.len()];
        for t in (0..frames).rev() {
            self.backward_restart(&mut beta);
            prev_beta.fill(ZERO);
            let alphas = &alpha[t * states..(t + 1) * states];
            let row = &scores[t * pdfs..(t + 1) * pdfs];
            let occ_row = &mut occ[t * pdfs..(t + 1) * pdfs];
            for ((&score, arcs), occ_pdf) in row.iter().zip(&self.by_pdf).zip(occ_row) {
                if score == ZERO {
                    continue;
                }
                let mut pdf_prob = 0.0;
                for a in arcs {
                    let continuation = ((score + a.weight) + beta[a.dst]) - scales[t];
                    prev_beta[a.src] = logadd(prev_beta[a.src], continuation);
                    pdf_prob += (alphas[a.src] + continuation).exp();
                }
                *occ_pdf = pdf_prob;
            }
            std::mem::swap(&mut beta, &mut prev_beta);
        }
        Ok((z, occ))
    }
}

impl ChainGraph {
    pub(crate) fn new(
        num_states: usize,
        num_pdfs: usize,
        arcs: Vec<ArcInput>,
        initial: Vec<f64>,
        finals: Vec<f64>,
    ) -> Result<Self, String> {
        let graph = WeightedGraph::new(num_states, num_pdfs, arcs, initial, finals)?;
        Ok(Self {
            num_pdfs,
            kaldi_score_limits: false,
            topology: Topology::Weighted(graph),
        })
    }

    pub(crate) fn kaldi_denominator(
        num_states: usize,
        num_pdfs: usize,
        arcs: Vec<ArcInput>,
        start: usize,
        fst_finals: Vec<f64>,
        leaky_hmm_coefficient: f64,
    ) -> Result<Self, String> {
        if start >= num_states || !(0.0..1.0).contains(&leaky_hmm_coefficient) {
            return Err("invalid denominator start state or leaky HMM coefficient".into());
        }
        let mut initial = vec![ZERO; num_states];
        initial[start] = 0.0;
        let mut g = WeightedGraph::new(num_states, num_pdfs, arcs, initial, vec![0.0; num_states])?;
        g.initial = g.kaldi_initial(start, &fst_finals)?;
        g.log_leak = leaky_hmm_coefficient.ln();
        g.probabilities = scaled::ProbabilityGraph::new(&g);
        Ok(Self {
            num_pdfs,
            kaldi_score_limits: true,
            topology: Topology::Weighted(g),
        })
    }

    pub(crate) fn time_synchronous(
        num_states: usize,
        num_pdfs: usize,
        mut arcs: Vec<ArcInput>,
        initial: Vec<f64>,
        finals: Vec<f64>,
        times: Vec<usize>,
    ) -> Result<Self, String> {
        if times.len() != num_states
            || num_states == 0
            || num_pdfs == 0
            || initial.len() != num_states
            || finals.len() != num_states
        {
            return Err("invalid time-synchronous graph dimensions".into());
        }
        let frames = *times.iter().max().unwrap();
        if frames >= num_states
            || frames.checked_mul(num_pdfs).is_none()
            || !initial.iter().any(|x| x.is_finite())
            || !finals.iter().any(|x| x.is_finite())
        {
            return Err("invalid supervision length or missing initial/final state".into());
        }
        for s in 0..num_states {
            if !valid_weight(initial[s])
                || !valid_weight(finals[s])
                || (initial[s] != ZERO && times[s] != 0)
                || (finals[s] != ZERO && times[s] != frames)
            {
                return Err("supervision initial or final weight at invalid time".into());
            }
        }
        for (src, dst, pdf, weight) in &mut arcs {
            if *src >= num_states
                || *dst >= num_states
                || *pdf >= num_pdfs
                || !valid_weight(*weight)
                || times[*dst] != times[*src] + 1
            {
                return Err("invalid time-synchronous graph arc".into());
            }
            *pdf += times[*src] * num_pdfs;
        }
        arcs.retain(|a| a.3 != ZERO);
        arcs.sort_by_key(|a| times[a.0]);
        Ok(Self {
            num_pdfs,
            kaldi_score_limits: false,
            topology: Topology::Layered(LayeredGraph {
                arcs,
                initial,
                finals,
                frames,
            }),
        })
    }

    pub(crate) fn linear(num_pdfs: usize, labels: &[usize]) -> Result<Self, String> {
        if num_pdfs == 0 || labels.iter().any(|&label| label >= num_pdfs) {
            return Err("invalid pdf in linear supervision or zero pdf dimension".into());
        }
        Ok(Self {
            num_pdfs,
            kaldi_score_limits: false,
            topology: Topology::Linear(labels.to_vec()),
        })
    }

    pub(crate) fn denominator_initial(&self) -> Result<&[f64], String> {
        if let Topology::Weighted(graph) = &self.topology {
            if self.kaldi_score_limits {
                return Ok(&graph.initial);
            }
        }
        Err("expected a Kaldi denominator graph".into())
    }

    pub(crate) fn num_pdfs(&self) -> usize {
        self.num_pdfs
    }

    pub(crate) fn alignment_log_mass(&self, labels: &[usize]) -> Result<f64, String> {
        if labels.iter().any(|&label| label >= self.num_pdfs) {
            return Err("alignment pdf out of range".into());
        }
        match &self.topology {
            Topology::Weighted(g) => g.alignment_log_mass(labels),
            Topology::Layered(g) => {
                if labels.len() != g.frames {
                    return Err(NO_PATH.into());
                }
                let mut alpha = g.initial.clone();
                for &(src, dst, index, weight) in &g.arcs {
                    if labels[index / self.num_pdfs] == index % self.num_pdfs {
                        alpha[dst] = logadd(alpha[dst], alpha[src] + weight);
                    }
                }
                finite_mass(logdot(&alpha, &g.finals))
            }
            Topology::Linear(expected) if expected == labels => Ok(0.0),
            Topology::Linear(_) => Err(NO_PATH.into()),
        }
    }

    fn centered_forward_backward(
        &self,
        centered: &[f64],
        frames: usize,
    ) -> Result<(f64, Vec<f64>), String> {
        match &self.topology {
            Topology::Weighted(g) => {
                if let Some(result) = g
                    .probabilities
                    .as_ref()
                    .and_then(|p| p.compute(centered, frames))
                {
                    return Ok(result);
                }
                g.forward_backward(centered, frames)
            }
            Topology::Layered(g) => g.forward_backward(centered, frames),
            Topology::Linear(labels) => {
                if labels.len() != frames {
                    return Err("linear supervision length differs from frame count".into());
                }
                let mut occ = vec![0.0; centered.len()];
                let mut z = 0.0;
                for (t, &label) in labels.iter().enumerate() {
                    let index = t * self.num_pdfs + label;
                    z += centered[index];
                    occ[index] = 1.0;
                }
                Ok((finite_mass(z)?, occ))
            }
        }
    }

    pub(crate) fn forward_backward(
        &self,
        scores: &[f64],
        frames: usize,
    ) -> Result<(f64, Vec<f64>), String> {
        let (centered, offset) =
            center_scores(scores, frames, self.num_pdfs, self.kaldi_score_limits)?;
        let (z, occ) = self.centered_forward_backward(&centered, frames)?;
        Ok((finite_mass(z + offset)?, occ))
    }
}

// Each complete path emits exactly once per frame. Removing the same constant
// from every score at a frame preserves both its posterior and the MMI ratio.
fn center_scores(
    scores: &[f64],
    frames: usize,
    pdfs: usize,
    kaldi_limits: bool,
) -> Result<(Vec<f64>, f64), String> {
    if frames.checked_mul(pdfs) != Some(scores.len()) {
        return Err("score matrix shape differs from frame and pdf counts".into());
    }
    let mut centered = Vec::with_capacity(scores.len());
    let mut offset = 0.0;
    for row in scores.chunks_exact(pdfs) {
        if !row.iter().copied().all(valid_weight) {
            return Err("invalid acoustic score".into());
        }
        // Kaldi computes exp(clamp(score, -30, 30)) in its denominator,
        // but returns the occupation even when the unclamped score saturates.
        let limited = |s: f64| {
            if kaldi_limits {
                s.clamp(-30.0, 30.0)
            } else {
                s
            }
        };
        let max = finite_mass(limited(row.iter().copied().fold(ZERO, f64::max)))?;
        offset += max;
        centered.extend(row.iter().map(|&s| limited(s) - max));
    }
    Ok((centered, offset))
}

/// Log numerator mass minus log denominator mass and its derivative with
/// respect to the unnormalized acoustic scores, summed over all frames. Kaldi
/// denominators retain Kaldi's occupancy surrogate for saturated scores.
pub(crate) fn lf_mmi(
    numerator: &ChainGraph,
    denominator: &ChainGraph,
    scores: &[f64],
    frames: usize,
) -> Result<(f64, Vec<f64>), String> {
    if numerator.num_pdfs() != denominator.num_pdfs() {
        return Err("numerator and denominator pdf counts differ".into());
    }
    let (centered, num_offset) = center_scores(
        scores,
        frames,
        numerator.num_pdfs(),
        numerator.kaldi_score_limits,
    )?;
    let (num, mut gradient) = numerator.centered_forward_backward(&centered, frames)?;
    let limits_differ = numerator.kaldi_score_limits != denominator.kaldi_score_limits
        && scores.iter().any(|s| !(-30.0..=30.0).contains(s));
    let (den, den_occ, correction) = if limits_differ {
        let (den_scores, den_offset) = center_scores(
            scores,
            frames,
            denominator.num_pdfs(),
            denominator.kaldi_score_limits,
        )?;
        let (den, occ) = denominator.centered_forward_backward(&den_scores, frames)?;
        (den, occ, num_offset - den_offset)
    } else {
        let (den, occ) = denominator.centered_forward_backward(&centered, frames)?;
        (den, occ, 0.0)
    };
    for (d, occupancy) in gradient.iter_mut().zip(den_occ) {
        *d -= occupancy;
    }
    Ok((finite_mass((num - den) + correction)?, gradient))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() < tolerance,
            "{actual} != {expected}"
        );
    }

    // Enumerate entire paths in ordinary probability space, including
    // distinct parallel arcs. A path explicitly carries its emitted labels.
    fn enumerate(
        arcs: &[(usize, usize, usize, f64)],
        initial: &[f64],
        finals: &[f64],
        scores: &[f64],
        pdfs: usize,
        leak: f64,
    ) -> (f64, Vec<f64>) {
        let mut paths: Vec<_> = initial
            .iter()
            .enumerate()
            .map(|(s, w)| (s, w.exp(), Vec::new()))
            .collect();
        for t in 0..=scores.len() / pdfs {
            if leak != 0.0 {
                let restarts: Vec<_> = paths
                    .iter()
                    .flat_map(|(_, p, labels)| {
                        initial
                            .iter()
                            .enumerate()
                            .map(move |(dst, lw)| (dst, p * leak * lw.exp(), labels.clone()))
                    })
                    .collect();
                paths.extend(restarts);
            }
            if t * pdfs == scores.len() {
                break;
            }
            let mut extended = Vec::new();
            for (src, prob, labels) in paths {
                for &(_, dst, label, w) in arcs.iter().filter(|a| a.0 == src) {
                    let mut emitted = labels.clone();
                    emitted.push(label);
                    extended.push((
                        dst,
                        prob * w.exp() * scores[t * pdfs + label].exp(),
                        emitted,
                    ));
                }
            }
            paths = extended;
        }
        let mut total = 0.0;
        let mut occ = vec![0.0; scores.len()];
        for (s, p, labels) in paths {
            let weight = p * finals[s].exp();
            total += weight;
            for (t, label) in labels.into_iter().enumerate() {
                occ[t * pdfs + label] += weight;
            }
        }
        occ.iter_mut().for_each(|v| *v /= total);
        (total.ln(), occ)
    }

    #[test]
    fn graph_likelihood_and_occupations_match_complete_paths() {
        let arcs = vec![
            (0, 0, 0, -0.2),
            (0, 1, 1, -0.4),
            (0, 1, 1, -1.2),
            (1, 1, 2, 0.1),
            (1, 0, 1, -0.9),
        ];
        let initial = vec![-0.8, -1.2];
        let finals = vec![-1.2, 0.3];
        let scores = [0.3, -0.9, 1.1, 0.5, -0.3, -0.2, -0.9, 0.8, 1.9];
        let expected = enumerate(&arcs, &initial, &finals, &scores, 3, 0.0);
        let g = ChainGraph::new(2, 3, arcs, initial, finals).unwrap();
        let (z, occ) = g.forward_backward(&scores, 3).unwrap();
        approx(z, expected.0, 1.0e-12);
        for (actual, expected) in occ.iter().zip(expected.1) {
            approx(*actual, expected, 1.0e-12);
        }
    }

    #[test]
    fn leaky_denominator_matches_explicit_restarts_and_lf_mmi_finite_differences() {
        let arcs = vec![(0, 1, 0, 0.0), (1, 0, 1, -0.3), (1, 1, 1, -1.0)];
        let den =
            ChainGraph::kaldi_denominator(2, 2, arcs.clone(), 0, vec![-0.5, -0.82], 0.17).unwrap();
        // Compute the normalized two-state Markov process independently.
        let exp = |w: f32| f64::from(w.exp());
        let p00_to1 = 1.0 / (1.0 + exp(-0.5));
        let outgoing1 = exp(-0.3) + exp(-1.0) + exp(-0.82);
        let mut p0 = 1.0;
        let mut avg0 = 0.0;
        for _ in 0..100 {
            avg0 += p0 / 100.0;
            let to0 = (1.0 - p0) * exp(-0.3) / outgoing1;
            let to1 = p0 * p00_to1 + (1.0 - p0) * exp(-1.0) / outgoing1;
            p0 = to0 / (to0 + to1);
        }
        let initial = [
            f64::from(avg0 as f32).ln(),
            f64::from((1.0 - avg0) as f32).ln(),
        ];
        let mut scores = vec![0.7, -0.9, -0.21, 0.92, 0.13, -1.7];
        let expected = enumerate(&arcs, &initial, &[0.0, 0.0], &scores, 2, 0.17);
        let (z, occ) = den.forward_backward(&scores, 3).unwrap();
        approx(z, expected.0, 2.0e-12);
        for (a, e) in occ.iter().zip(expected.1) {
            approx(*a, e, 2.0e-12);
        }

        let num = ChainGraph::new(
            2,
            2,
            vec![(0, 0, 0, -1.0), (0, 1, 0, -0.3), (1, 1, 1, 0.2)],
            vec![0.0, f64::NEG_INFINITY],
            vec![-1.7, 0.1],
        )
        .unwrap();
        let (_, gradient) = lf_mmi(&num, &den, &scores, 3).unwrap();
        for (i, &deriv) in gradient.iter().enumerate() {
            let original = scores[i];
            scores[i] = original + 1.0e-5;
            let up = lf_mmi(&num, &den, &scores, 3).unwrap().0;
            scores[i] = original - 1.0e-5;
            let down = lf_mmi(&num, &den, &scores, 3).unwrap().0;
            scores[i] = original;
            approx(deriv, (up - down) / 2.0e-5, 1.0e-9);
        }
        for frame in gradient.chunks_exact(2) {
            approx(frame.iter().sum(), 0.0, 1.0e-12);
        }
    }

    #[test]
    fn time_synchronous_numerator_matches_full_chart_with_reordered_states() {
        let times = vec![1, 2, 0, 1, 2];
        let arcs = vec![
            (0, 1, 1, -0.7),
            (2, 0, 0, 0.1),
            (3, 1, 0, -0.8),
            (2, 3, 1, 0.0),
            (3, 4, 1, 0.2),
        ];
        let initial = vec![ZERO, ZERO, 0.0, ZERO, ZERO];
        let finals = vec![ZERO, -0.5, ZERO, ZERO, 0.4];
        let graph = ChainGraph::new(5, 2, arcs.clone(), initial.clone(), finals.clone()).unwrap();
        let layered = ChainGraph::time_synchronous(
            5,
            2,
            arcs.clone(),
            initial.clone(),
            finals.clone(),
            times,
        )
        .unwrap();
        let scores = [1.3, 0.11, -0.85, 0.22];
        let (z, expected) = graph.forward_backward(&scores, 2).unwrap();
        let (z_layered, got) = layered.forward_backward(&scores, 2).unwrap();
        approx(z, z_layered, 1e-12);
        for (a, b) in expected.iter().zip(got) {
            approx(*a, b, 1e-12);
        }
        approx(
            graph.alignment_log_mass(&[1, 1]).unwrap(),
            layered.alignment_log_mass(&[1, 1]).unwrap(),
            1e-12,
        );
        assert!(
            ChainGraph::time_synchronous(5, 2, arcs, initial, finals, vec![1, 2, 0, 0, 2]).is_err()
        );
    }

    #[test]
    fn hard_labels_stay_linear_and_common_frame_shifts_cancel() {
        let num = ChainGraph::linear(2, &[0, 1]).unwrap();
        let den = ChainGraph::new(
            1,
            2,
            vec![(0, 0, 0, 0.0), (0, 0, 1, 0.0)],
            vec![0.0],
            vec![0.0],
        )
        .unwrap();
        let (z, gradient) = lf_mmi(&num, &den, &[1.0, 2.0, 0.0, -2.0], 2).unwrap();
        let shifted = lf_mmi(
            &num,
            &den,
            &[1.0e12 + 1.0, 1.0e12 + 2.0, -1.0e11, -1.0e11 - 2.0],
            2,
        )
        .unwrap();
        approx(z, -(1.0f64.exp().ln_1p() + 2.0f64.exp().ln_1p()), 1.0e-12);
        assert_eq!((z, gradient), shifted);
        let labels: Vec<_> = (0..10_000).map(|i| i % 2).collect();
        let g = ChainGraph::linear(2, &labels).unwrap();
        let (_, occ) = g.forward_backward(&vec![0.0; 20_000], 10_000).unwrap();
        assert_eq!(occ.iter().sum::<f64>(), 10_000.0);
    }

    #[test]
    fn kaldi_denominator_limits_scores_and_returns_unmasked_occupations() {
        let arcs = vec![(0, 0, 0, 0.0), (0, 0, 1, 0.0)];
        let den = ChainGraph::kaldi_denominator(1, 2, arcs.clone(), 0, vec![0.0], 0.0).unwrap();
        let exact = ChainGraph::new(1, 2, arcs, vec![0.0], vec![0.0]).unwrap();
        let scores = [100.0, 90.0, -70.0, -80.0];
        let (z, occ) = den.forward_backward(&scores, 2).unwrap();
        approx(z, 2.0 * 2.0f64.ln(), 1e-12);
        assert!(occ.iter().all(|&p| (p - 0.5).abs() < 1e-12));
        let (ratio, gradient) = lf_mmi(&exact, &den, &scores, 2).unwrap();
        let exact_z = 30.0 + 2.0 * (-10.0f64).exp().ln_1p();
        approx(ratio, exact_z - z, 1e-12);
        approx(gradient[0], (1.0 + (-10.0f64).exp()).recip() - 0.5, 1e-12);
    }

    #[test]
    fn aligned_mass_uses_every_matching_path_without_optional_restarts() {
        let arcs = vec![
            (0, 0, 0, -1.2),
            (0, 1, 0, -0.5),
            (0, 1, 0, -0.8),
            (1, 0, 1, -0.3),
            (1, 1, 0, -0.9),
        ];
        let graph =
            ChainGraph::kaldi_denominator(2, 2, arcs.clone(), 0, vec![-0.3, -0.4], 0.2).unwrap();
        let plain = ChainGraph::kaldi_denominator(2, 2, arcs, 0, vec![-0.3, -0.4], 0.0).unwrap();
        let scores = [0.0, ZERO, ZERO, 0.0, 0.0, ZERO];
        let expected = plain.forward_backward(&scores, 3).unwrap().0;
        approx(
            graph.alignment_log_mass(&[0, 1, 0]).unwrap(),
            expected,
            1.0e-12,
        );
        assert!(graph.alignment_log_mass(&[1, 1]).is_err());
        assert!(plain.alignment_log_mass(&[2]).is_err());
        approx(plain.alignment_log_mass(&[]).unwrap(), 0.0, 1.0e-7);
    }

    #[test]
    fn graph_rejects_missing_paths_and_invalid_shapes_or_weights() {
        let inf = f64::NEG_INFINITY;
        let g =
            ChainGraph::new(2, 2, vec![(0, 1, 0, 0.0)], vec![0.0, inf], vec![inf, 0.0]).unwrap();
        assert!(g.forward_backward(&[0.0, 0.0, 0.0, 0.0], 2).is_err());
        assert!(g.forward_backward(&[inf, 0.3], 1).is_err());
        assert!(g.forward_backward(&[1.0], 1).is_err());
        assert!(g.forward_backward(&[1.0, f64::NAN], 1).is_err());
        assert!(g.forward_backward(&[], 0).is_err());
        assert!(ChainGraph::new(1, 1, vec![(0, 0, 1, 0.0)], vec![0.0], vec![0.0]).is_err());
        assert!(
            ChainGraph::new(1, 1, vec![(0, 0, 0, f64::INFINITY)], vec![0.0], vec![0.0]).is_err()
        );
        assert!(ChainGraph::new(1, 1, vec![], vec![0.0], vec![inf]).is_err());
        assert!(ChainGraph::linear(1, &[1]).is_err());
        let empty = ChainGraph::linear(1, &[]).unwrap();
        assert_eq!(empty.forward_backward(&[], 0).unwrap(), (0.0, vec![]));
        assert!(empty.forward_backward(&[0.0], 1).is_err());
    }
}
