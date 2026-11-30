//! Scoring and bootstrap routines adapted in Rust from Kaldi.
//! See licenses/Kaldi-port-notices.txt and licenses/Kaldi-COPYING.txt for attributions and terms.
use pyo3::prelude::*;

#[derive(Clone, Copy, Default)]
struct Edits {
    insertions: usize,
    deletions: usize,
    substitutions: usize,
}

impl Edits {
    fn count(self) -> usize {
        self.insertions + self.deletions + self.substitutions
    }
}

/// Return (insertions, deletions, substitutions) using Kaldi's tie-breaking order.
#[pyfunction]
pub fn word_errors(reference: Vec<String>, hypothesis: Vec<String>) -> (usize, usize, usize) {
    let mut previous: Vec<_> = (0..=reference.len())
        .map(|deletions| Edits {
            deletions,
            ..Edits::default()
        })
        .collect();
    let mut current = previous.clone();
    for word in &hypothesis {
        current[0] = Edits {
            insertions: previous[0].insertions + 1,
            ..previous[0]
        };
        for (i, expected) in reference.iter().enumerate() {
            let insert = Edits {
                insertions: previous[i + 1].insertions + 1,
                ..previous[i + 1]
            };
            let delete = Edits {
                deletions: current[i].deletions + 1,
                ..current[i]
            };
            let substitute = Edits {
                substitutions: previous[i].substitutions + usize::from(expected != word),
                ..previous[i]
            };
            // The reference scorer prefers an insertion over a deletion over a
            // substitution on ties, even when word error totals are identical.
            current[i + 1] = [insert, delete, substitute]
                .into_iter()
                .min_by_key(|edits| edits.count())
                .unwrap();
        }
        std::mem::swap(&mut current, &mut previous);
    }
    let result = previous[reference.len()];
    (result.insertions, result.deletions, result.substitutions)
}

/// Rust adaptation of Kaldi's util/edit-distance-inl.h alignment traceback.
/// Match/substitute wins ties, followed by deletion and then insertion.
#[pyfunction]
pub fn _align_words(
    reference: Vec<String>,
    hypothesis: Vec<String>,
    gap: &str,
) -> Vec<(String, String)> {
    let width = hypothesis.len() + 1;
    let mut previous: Vec<_> = (0..width).collect();
    let mut current = vec![0; width];
    let mut steps = vec![0u8; reference.len() * hypothesis.len()];
    for (i, a) in reference.iter().enumerate() {
        current[0] = i + 1;
        for (j, b) in hypothesis.iter().enumerate() {
            let diag = previous[j] + usize::from(a != b);
            let del = previous[j + 1] + 1;
            let ins = current[j] + 1;
            let (cost, step) = (diag, 0).min((del, 1)).min((ins, 2));
            current[j + 1] = cost;
            steps[i * hypothesis.len() + j] = step;
        }
        std::mem::swap(&mut current, &mut previous);
    }
    let (mut i, mut j) = (reference.len(), hypothesis.len());
    let mut result = Vec::new();
    while i != 0 || j != 0 {
        let step = if i == 0 {
            2
        } else if j == 0 {
            1
        } else {
            steps[(i - 1) * hypothesis.len() + j - 1]
        };
        let a = if step == 2 {
            gap
        } else {
            i -= 1;
            &reference[i]
        };
        let b = if step == 1 {
            gap
        } else {
            j -= 1;
            &hypothesis[j]
        };
        result.push((a.to_owned(), b.to_owned()));
    }
    result.reverse();
    result
}

/// Bootstrap utterances with replacement using the Darwin reference draw order.
/// Column zero holds reference word counts, followed by one or two error counts.
#[pyfunction]
pub fn _bootstrap_wer(
    rows: Vec<(u64, u64, u64)>,
    replications: usize,
    paired: bool,
) -> PyResult<(Vec<(f32, f32)>, f32)> {
    if rows.is_empty() || replications == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "expected matched transcripts and positive replications",
        ));
    }
    let mut rng = crate::kaldi_random::Random(1);
    let mut draw = || rows[rng.next() % rows.len()];
    let mut intervals = Vec::new();
    for system in 0..if paired { 2 } else { 1 } {
        let (mut sum, mut squares) = (0f32, 0f32);
        for _ in 0..replications {
            let (mut words, mut errors) = (0u64, 0u64);
            for _ in 0..rows.len() {
                let (count, first, second) = draw();
                words += count;
                errors += if system == 0 { first } else { second };
            }
            let ratio = errors as f32 / words as f32;
            sum += ratio;
            squares += ratio * ratio;
        }
        let mean = sum / replications as f32;
        let radius = 1.96 * f64::from(squares / replications as f32 - mean * mean).sqrt();
        intervals.push((mean, radius as f32));
    }
    let mut improved = 0;
    if paired {
        for _ in 0..replications {
            let mut difference = 0i64;
            for _ in 0..rows.len() {
                let (_, first, second) = draw();
                difference += first as i64 - second as i64;
            }
            improved += usize::from(difference > 0);
        }
    }
    Ok((intervals, improved as f32 / replications as f32))
}
