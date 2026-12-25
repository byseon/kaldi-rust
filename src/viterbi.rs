use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashMap;

pub(crate) struct Arc {
    pub(crate) dest: usize,
    pub(crate) transition: usize,
    pub(crate) word: u32,
    pub(crate) pdf: usize,
    pub(crate) cost: f64,
}

#[derive(Default)]
pub(crate) struct State {
    pub(crate) emitting: Vec<Arc>,
    pub(crate) epsilons: Vec<(usize, f64, u32)>,
    pub(crate) final_cost: Option<f64>,
}

pub(crate) fn graph(
    text: &str,
    pdfs: &[usize],
    costs: Option<&[f64]>,
) -> Result<Vec<State>, String> {
    // OpenFst text uses the first listed state as the start. Intern arbitrary
    // numeric labels so memory use depends on the number of states.
    let mut states = Vec::<State>::new();
    let mut ids = HashMap::new();
    for (i, line) in text.lines().enumerate() {
        let fields: Vec<_> = line.split_whitespace().collect();
        if fields.is_empty() {
            continue;
        }
        let err = || format!("invalid numeric OpenFst transducer on line {}", i + 1);
        let mut state_id = |field: &str| -> Result<usize, String> {
            let key: u32 = field.parse().map_err(|_| err())?;
            Ok(*ids.entry(key).or_insert_with(|| {
                states.push(State::default());
                states.len() - 1
            }))
        };
        let src = state_id(fields[0])?;
        let weight = |field: Option<&&str>| -> Result<f64, String> {
            let w = field.unwrap_or(&"0").parse::<f64>().map_err(|_| err())?;
            if w.is_nan() || w == f64::NEG_INFINITY {
                return Err(err());
            }
            Ok(w)
        };
        match fields.len() {
            1 | 2 => states[src].final_cost = Some(weight(fields.get(1))?),
            4 | 5 => {
                let dest = state_id(fields[1])?;
                let transition: usize = fields[2].parse().map_err(|_| err())?;
                let word: u32 = fields[3].parse().map_err(|_| err())?; // word label
                let cost = weight(fields.get(4))?;
                if transition == 0 {
                    states[src].epsilons.push((dest, cost, word));
                } else {
                    let pdf = *pdfs
                        .get(transition - 1)
                        .ok_or_else(|| format!("transition ID {transition} has no pdf mapping"))?;
                    let cost = cost + costs.map_or(0.0, |c| c[transition - 1]);
                    states[src].emitting.push(Arc {
                        dest,
                        transition,
                        word,
                        pdf,
                        cost,
                    });
                }
            }
            _ => return Err(err()),
        }
    }
    if states.is_empty() {
        return Err("empty transcript graph".into());
    }
    Ok(states)
}

#[derive(Clone, Copy)]
struct Token {
    cost: f64,
    // Traceback node for the previous frame and ID for the current frame.
    back: usize,
    transition: usize,
    word_back: usize,
}

impl Token {
    const ABSENT: Self = Self {
        cost: f64::INFINITY,
        back: usize::MAX,
        transition: 0,
        word_back: usize::MAX,
    };
}

// Kaldi's token hash iterates the buckets in insertion order, then each
// bucket's items in insertion order. This affects pruning near the beam.
#[derive(Default)]
struct Scratch {
    chain: Vec<usize>,
    tail: Vec<usize>,
    first: Vec<usize>,
    stack: Vec<usize>,
    depth: Vec<usize>,
}
fn hash_order(ids: &mut [usize], buckets: usize, states: usize, buf: &mut Scratch) {
    if states <= buckets {
        return;
    }
    buf.first.clear();
    buf.chain.resize(states, usize::MAX);
    buf.tail.resize(buckets, usize::MAX);
    buf.tail.fill(usize::MAX);
    for &id in ids.iter() {
        let b = id % buckets;
        if buf.tail[b] == usize::MAX {
            buf.first.push(id)
        } else {
            buf.chain[buf.tail[b]] = id
        }
        buf.tail[b] = id;
        buf.chain[id] = usize::MAX;
    }
    let mut at = 0;
    for &head in &buf.first {
        let mut i = head;
        while i != usize::MAX {
            ids[at] = i;
            at += 1;
            i = buf.chain[i];
        }
    }
}
// Word labels may occur on epsilon arcs, including before or after a frame.
fn append_word(trace: &mut Vec<(usize, u32)>, previous: usize, label: u32) -> usize {
    if label == 0 {
        return previous;
    }
    trace.push((previous, label));
    trace.len() - 1
}

fn epsilon_closure(
    states: &[State],
    tokens: &mut [Token],
    ids: &mut Vec<usize>,
    cutoff: f64,
    hash_size: usize,
    mut word_trace: Option<&mut Vec<(usize, u32)>>,
    buf: &mut Scratch,
) -> Result<(), String> {
    hash_order(ids, hash_size, states.len(), buf);
    let stack = &mut buf.stack;
    stack.clear();
    stack.extend_from_slice(ids);
    let depth = &mut buf.depth;
    depth.resize(states.len(), 0);
    depth.fill(0);
    while let Some(s) = stack.pop() {
        let token = tokens[s];
        if token.cost > cutoff {
            continue;
        }
        for &(dest, weight, word) in &states[s].epsilons {
            let cost = token.cost + weight;
            if cost <= cutoff && cost < tokens[dest].cost {
                depth[dest] = depth[s] + 1;
                if depth[dest] >= states.len() {
                    return Err("negative-cost epsilon cycle in transcript graph".into());
                }
                if !tokens[dest].cost.is_finite() {
                    ids.push(dest);
                }
                tokens[dest] = Token {
                    cost,
                    word_back: word_trace.as_deref_mut().map_or(usize::MAX, |trace| {
                        append_word(trace, token.word_back, word)
                    }),
                    ..token
                };
                stack.push(dest);
            }
        }
    }
    hash_order(ids, hash_size, states.len(), buf);
    Ok(())
}

mod timing;
pub(crate) use timing::align_tiles;

type Alignment = (Vec<usize>, f64);

pub(crate) type LabeledAlignment = (Vec<usize>, Vec<u32>, f64);

pub(crate) fn search(
    states: &[State],
    start: usize,
    scores: &[Vec<f64>],
    scale: f64,
    beam: f64,
    min_active: usize,
) -> Result<Option<LabeledAlignment>, String> {
    let mut buf = Scratch::default();
    let mut traces = Vec::new();
    let mut word_trace = Vec::new();
    let mut active = vec![Token::ABSENT; states.len()];
    let mut next = active.clone();
    let mut ids = vec![start];
    let mut next_ids = Vec::new();
    let mut hash_size = 1000;
    let mut costs = Vec::new();
    active[start].cost = 0.0;
    epsilon_closure(
        states,
        &mut active,
        &mut ids,
        f64::INFINITY,
        hash_size,
        Some(&mut word_trace),
        &mut buf,
    )?;
    for frame in scores {
        let Some(&best_state) = ids
            .iter()
            .min_by(|&&a, &&b| active[a].cost.total_cmp(&active[b].cost))
        else {
            return Ok(None);
        };
        let best = active[best_state].cost;
        let mut cutoff = best + beam;
        let mut adaptive_beam = beam;
        if min_active > 0 {
            costs.clear();
            costs.extend(ids.iter().map(|&s| active[s].cost));
            let min_cut = if costs.len() <= min_active {
                f64::INFINITY
            } else {
                *costs.select_nth_unstable_by(min_active, f64::total_cmp).1
            };
            if min_cut > cutoff {
                cutoff = min_cut;
                adaptive_beam = f64::from((min_cut - best + 0.5) as f32);
            }
        }
        hash_size = hash_size.max(2 * ids.len());
        let next_cost = |base: f64, arc: &Arc| base + arc.cost - scale * frame[arc.pdf];
        let mut next_cut = states[best_state]
            .emitting
            .iter()
            .map(|arc| next_cost(best, arc) + adaptive_beam)
            .fold(f64::INFINITY, f64::min);
        next.fill(Token::ABSENT);
        next_ids.clear();
        for &s in &ids {
            let token = active[s];
            if token.cost >= cutoff {
                continue;
            }
            for arc in &states[s].emitting {
                let cost = next_cost(token.cost, arc);
                if cost < next_cut {
                    next_cut = next_cut.min(cost + adaptive_beam);
                    if cost < next[arc.dest].cost {
                        if !next[arc.dest].cost.is_finite() {
                            next_ids.push(arc.dest);
                        }
                        next[arc.dest] = Token {
                            cost,
                            back: token.back,
                            transition: arc.transition,
                            word_back: append_word(&mut word_trace, token.word_back, arc.word),
                        };
                    }
                }
            }
        }
        epsilon_closure(
            states,
            &mut next,
            &mut next_ids,
            next_cut,
            hash_size,
            Some(&mut word_trace),
            &mut buf,
        )?;
        for &s in &next_ids {
            let token = &mut next[s];
            traces.push((token.back, token.transition));
            token.back = traces.len() - 1;
        }
        std::mem::swap(&mut next, &mut active);
        std::mem::swap(&mut next_ids, &mut ids);
    }
    let winner = ids
        .iter()
        .filter_map(|&s| {
            let cost = active[s].cost + states[s].final_cost?;
            cost.is_finite()
                .then_some((cost, active[s].back, active[s].word_back))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0));
    let Some((cost, mut node, mut word_node)) = winner else {
        return Ok(None);
    };
    let mut path = Vec::with_capacity(scores.len());
    while node != usize::MAX {
        let (back, transition) = traces[node];
        path.push(transition);
        node = back;
    }
    path.reverse();
    let mut words = Vec::new();
    while word_node != usize::MAX {
        let (parent, word) = word_trace[word_node];
        words.push(word);
        word_node = parent;
    }
    words.reverse();
    Ok(Some((path, words, -cost)))
}

/// Align one utterance to a numeric OpenFst text transducer using frame-by-pdf
/// log-likelihoods. Input label zero is epsilon. Positive labels are Kaldi
/// transition IDs. The first element of transition_pdfs and transition_costs
/// belongs to transition ID 1. Supply scaled negative-log transition costs if
/// the graph was compiled without those weights. Returns (transition_ids,
/// scaled_log_score) for the best surviving final path. Beam and retry_beam
/// are cost widths; 0 disables retry. Raises ValueError for an unalignable
/// utterance. Positive-infinite beam searches all states.
#[pyfunction(signature=(fst_text, transition_pdfs, log_likelihoods, *, transition_costs=None, acoustic_scale=1.0, beam=10.0, retry_beam=0.0))]
#[allow(clippy::too_many_arguments)] // Keep the Python keyword options individually named.
fn viterbi_align(
    py: Python<'_>,
    fst_text: String,
    transition_pdfs: Vec<usize>,
    log_likelihoods: Vec<Vec<f64>>,
    transition_costs: Option<Vec<f64>>,
    acoustic_scale: f64,
    beam: f64,
    retry_beam: f64,
) -> PyResult<Alignment> {
    let align = || -> Result<Alignment, String> {
        if !acoustic_scale.is_finite() || acoustic_scale <= 0.0 {
            return Err("acoustic_scale must be finite and positive".into());
        }
        if beam.is_nan()
            || beam <= 0.0
            || retry_beam.is_nan()
            || (retry_beam != 0.0 && retry_beam <= beam)
        {
            return Err("beam must be positive and retry_beam must be larger or zero".into());
        }
        if let Some(costs) = &transition_costs {
            if costs.len() != transition_pdfs.len() || costs.iter().any(|x| !x.is_finite()) {
                return Err("transition_costs must be finite and match transition_pdfs".into());
            }
        }
        if let Some(first) = log_likelihoods.first() {
            if transition_pdfs.iter().any(|&pdf| pdf >= first.len())
                || log_likelihoods.iter().any(|row| {
                    row.len() != first.len()
                        || row.iter().any(|x| x.is_nan() || *x == f64::INFINITY)
                })
            {
                return Err("invalid likelihood matrix or pdf mapping".into());
            }
        }
        let states = graph(&fst_text, &transition_pdfs, transition_costs.as_deref())?;
        let mut result = search(&states, 0, &log_likelihoods, acoustic_scale, beam, 0)?;
        if result.is_none() && retry_beam != 0.0 {
            result = search(&states, 0, &log_likelihoods, acoustic_scale, retry_beam, 0)?;
        }
        result
            .map(|(ids, _, score)| (ids, score))
            .ok_or_else(|| "no final path for this utterance within the beam".into())
    };
    py.detach(align).map_err(PyValueError::new_err)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(viterbi_align, module)?)
}
