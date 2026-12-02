//! SplitMix64, a small generator with a fixed seed, so that random problems are the same on
//! every run and every target without a dependency on `rand`, and the factor model the unit
//! tests draw returns from.

use nalgebra::{DMatrix, DVector};

/// SplitMix64 (Steele, Lea and Flood, 2014), from its seed.
#[derive(Debug, Clone)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// The generator that starts from `seed`.
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A uniform draw in [0, 1), from the top 53 bits.
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A uniform draw in (0, 1), half a step in from each end, so that it's never 0.
    pub fn open_uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// A standard normal draw, by Box-Muller from two open draws.
    pub fn normal(&mut self) -> f64 {
        let (u, v) = (self.open_uniform(), self.open_uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// `periods` rows of returns for `assets` assets from a three-factor model, drawn from `seed`:
/// correlated, in general position, and the same on every run.
pub fn factor_returns(assets: usize, periods: usize, seed: u64) -> DMatrix<f64> {
    let mut rng = SplitMix64::new(seed);
    let exposures = DMatrix::from_fn(assets, 3, |_, _| 0.5 + rng.normal().abs());
    let noise = DVector::from_fn(assets, |_, _| 0.005 + 0.01 * rng.normal().abs());
    let factors = DMatrix::from_fn(periods, 3, |_, _| 0.006 * rng.normal());
    let common = &factors * exposures.transpose();
    DMatrix::from_fn(periods, assets, |t, i| {
        0.0004 + common[(t, i)] + noise[i] * rng.normal()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn the_generator_is_splitmix64() {
        // The first outputs from a seed of 0, as the reference implementation gives them. Every
        // random problem the tests draw comes from these, so they mustn't change.
        let mut rng = SplitMix64::new(0);
        assert_eq!(rng.next_u64(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(rng.next_u64(), 0x6e78_9e6a_a1b9_65f4);
        assert_eq!(rng.next_u64(), 0x06c4_5d18_8009_454f);
    }

    #[test]
    fn each_draw_takes_the_top_53_bits() {
        // 0xe220a8397b1dcdaf has 0x1c4415072f63b9 in its top 53 bits.
        let top = 0x1c_4415_072f_63b9_u64 as f64;
        let scale = (1u64 << 53) as f64;
        assert_eq!(SplitMix64::new(0).uniform(), top / scale);
        assert_eq!(SplitMix64::new(0).open_uniform(), (top + 0.5) / scale);
    }
}
