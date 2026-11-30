//! Replace lattice acoustic scores using features aligned to each state's frame time.
use crate::align_cli::_AlignmentModel;
use crate::feature_archive::codec;
use crate::lattice::KaldiLattice;
use crate::train_graph_model::invalid;
use pyo3::prelude::*;
use std::collections::HashMap;

impl KaldiLattice {
    pub(crate) fn rescore_gmm(
        &self,
        model: &_AlignmentModel,
        features: &[u8],
        old_scale: f32,
    ) -> PyResult<Self> {
        if !old_scale.is_finite() {
            return Err(invalid("invalid old acoustic scale"));
        }
        let mat = codec::decode(features).map_err(invalid)?;
        let d = model.models[0].dim();
        if mat.cols != d {
            return Err(invalid(
                "lattice rescore feature dimension differs from model",
            ));
        }
        let order = self.order()?;
        let times = self.times(&order)?;
        let mut cache = vec![HashMap::new(); mat.rows];
        let mut scratch = Vec::new();
        let mut rescore = |ids: &[u32], time: usize, old: f32| -> PyResult<f32> {
            let mut ac = old * old_scale;
            if !ids.is_empty() && time.checked_add(ids.len()).is_none_or(|end| end > mat.rows) {
                return Err(invalid("lattice extends beyond available feature frames"));
            }
            for (offset, &tid) in ids.iter().enumerate() {
                let t = time + offset;
                let pdf = model
                    .transitions
                    .get((tid as usize).wrapping_sub(1))
                    .ok_or_else(|| invalid("unknown lattice transition ID"))?
                    .pdf;
                let score = match cache[t].entry(pdf) {
                    std::collections::hash_map::Entry::Occupied(v) => *v.get(),
                    std::collections::hash_map::Entry::Vacant(v) => {
                        let value = model.models[pdf]
                            .score_frame(&mat.data[t * d..(t + 1) * d], &mut scratch)?
                            as f32;
                        v.insert(value);
                        value
                    }
                };
                ac -= score;
            }
            Ok(ac)
        };
        let mut result = self.clone();
        for (s, (fw, arcs)) in result.states.iter_mut().enumerate() {
            let t = times[s];
            if t == usize::MAX {
                continue;
            }
            for (_, _, _, a, ids) in arcs {
                *a = rescore(ids, t, *a)?;
            }
            if let Some((_, a, ids)) = fw {
                if t + ids.len() != mat.rows {
                    return Err(invalid("lattice and features have different durations"));
                }
                *a = rescore(ids, t, *a)?;
            }
        }
        Ok(result)
    }
}
