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
