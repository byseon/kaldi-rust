//! Forward split-radix real FFT following Kaldi's matrix/srfft.cc.
//! Copyright 2009–2011 Microsoft Corporation and Go Vivace Inc.
//! Kaldi's implementation credits Henrique S. Malvar, *Signal Processing with
//! Lapped Transforms* (1992). This port retains its arithmetic ordering.
//! Licensed under the Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0).

type Complex = (f32, f32);

#[derive(Clone, Copy)]
struct Rotation {
    cos: f32,
    minus_sum: f32,
    difference: f32,
}

impl Rotation {
    fn new(angle: f64) -> Self {
        let (sin, cos) = (angle as f32).sin_cos();
        Self {
            cos,
            minus_sum: -(sin + cos),
            difference: sin - cos,
        }
    }
    fn apply(self, (re, im): Complex) -> Complex {
        let t = self.cos * (re + im);
        (
            self.difference.mul_add(im, t),
            self.minus_sum.mul_add(re, t),
        )
    }
}

pub(super) struct RealFft {
    rotations: Vec<Vec<(Rotation, Rotation)>>,
    real_roots: Vec<Complex>,
    workspace: Vec<Complex>,
    permutation: Vec<usize>,
}

impl RealFft {
    pub(super) fn new(size: usize) -> Self {
        assert!(size.is_power_of_two() && size >= 4);
        let n = size / 2;
        let rotations = (0..=n.ilog2())
            .map(|level| {
                let length = 1usize << level;
                (0..length / 4)
                    .map(|j| {
                        let angle = std::f64::consts::TAU / length as f64;
                        (
                            Rotation::new(j as f64 * angle),
                            Rotation::new((3 * j) as f64 * angle),
                        )
                    })
                    .collect()
            })
            .collect();
        let (s, c) = (-(std::f64::consts::TAU / size as f64) as f32).sin_cos();
        let mut root = (1f32, 0f32);
        let real_roots = (1..=n / 2)
            .map(|_| {
                root = (
                    root.0.mul_add(c, -root.1 * s),
                    root.0.mul_add(s, root.1 * c),
                );
                root
            })
            .collect();
        let permutation = (0..n)
            .map(|i| i.reverse_bits() >> (usize::BITS - n.ilog2()))
            .collect();
        Self {
            rotations,
            real_roots,
            workspace: vec![(0., 0.); n],
            permutation,
        }
    }

    /// Pack DC and Nyquist first, then alternate real and imaginary components.
    pub(super) fn compute(&mut self, frame: &mut [f32]) {
        for (z, pair) in self.workspace.iter_mut().zip(frame.chunks_exact(2)) {
            *z = (pair[0], pair[1]);
        }
        split_radix(&mut self.workspace, &self.rotations);
        let complex = |k: usize| self.workspace[self.permutation[k]];
        let n = self.workspace.len();
        let (dc_re, dc_im) = complex(0);
        frame[0] = dc_re + dc_im;
        frame[1] = dc_re - dc_im;
        for (i, &(cos, sin)) in self.real_roots.iter().enumerate() {
            let k = i + 1;
            let (ar, ai) = complex(k);
            let (br, bi) = complex(n - k);
            let cr = 0.5 * (ar + br);
            let ci = 0.5 * (ai - bi);
            let dr = 0.5 * (ai + bi);
            let di = -0.5 * (ar - br);
            let re = cos.mul_add(dr, -(sin * di));
            let im = cos.mul_add(di, sin * dr);
            frame[2 * k] = cr + re;
            frame[2 * k + 1] = ci + im;
            if k != n - k {
                frame[2 * (n - k)] = cr - re;
                frame[2 * (n - k) + 1] = im - ci;
            }
        }
    }
}

fn split_radix(data: &mut [Complex], tables: &[Vec<(Rotation, Rotation)>]) {
    let n = data.len();
    if n == 1 {
        return;
    }
    let (even, odd) = data.split_at_mut(n / 2);
    for (left, right) in even.iter_mut().zip(odd.iter_mut()) {
        let (ar, ai) = *left;
        let (br, bi) = *right;
        *left = (ar + br, ai + bi);
        *right = (ar - br, ai - bi);
    }
    if n == 2 {
        return;
    }
    let (one, three) = odd.split_at_mut(n / 4);
    for k in 0..n / 4 {
        let (ar, ai) = one[k];
        let (br, bi) = three[k];
        one[k] = (ar + bi, ai - br);
        three[k] = (ar - bi, ai + br);
        if k == 0 {
            continue;
        }
        if k == n / 8 {
            let h = std::f32::consts::FRAC_1_SQRT_2;
            let (r, i) = one[k];
            one[k] = (h * (r + i), h * (i - r));
            let (r, i) = three[k];
            three[k] = (h * (i - r), -h * (r + i));
        } else {
            let (a, b) = tables[n.ilog2() as usize][k];
            one[k] = a.apply(one[k]);
            three[k] = b.apply(three[k]);
        }
    }
    split_radix(even, tables);
    split_radix(one, tables);
    split_radix(three, tables);
}

pub(super) fn power_spectrum(frame: &mut [f32]) {
    let nyquist = frame[1] * frame[1];
    frame[0] *= frame[0];
    for k in 1..frame.len() / 2 {
        let (real, imag) = (frame[2 * k], frame[2 * k + 1]);
        frame[k] = real.mul_add(real, imag * imag);
    }
    frame[frame.len() / 2] = nyquist;
}
