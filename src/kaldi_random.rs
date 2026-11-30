//! Process-local reproduction of the Darwin CPU reference's rand() sequence.
pub(crate) struct Random(pub(crate) u32);

impl Random {
    pub(crate) fn next(&mut self) -> usize {
        let seed = if self.0 == 0 { 123459876 } else { self.0 };
        self.0 = (u64::from(seed) * 16807 % 2147483647) as u32;
        self.0 as usize
    }

    pub(crate) fn uniform(&mut self) -> f32 {
        ((self.next() as f64 + 1.0) / 2147483649.0) as f32
    }

    pub(crate) fn prune(&mut self, weight: f32, threshold: f32) -> f32 {
        if weight == 0.0 || weight.abs() >= threshold {
            weight
        } else if self.uniform() <= weight.abs() / threshold {
            threshold.copysign(weight)
        } else {
            0.0
        }
    }

    pub(crate) fn gaussian(&mut self) -> f32 {
        let radius = (-2.0 * self.uniform().ln()).sqrt();
        let angle = (std::f64::consts::TAU * f64::from(self.uniform())) as f32;
        radius * angle.cos()
    }
}
