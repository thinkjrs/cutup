//! [`Herc`]: Hierarchical Equal Risk Contribution.

use super::{cluster_variance, inverse_variance_weights, summable};
use crate::{
    Allocation, Context, CovarianceConfig, CutupError, Linkage, Returns, Solution, Weights, cluster,
};

#[cfg(feature = "serde")]
mod serde_impl;

/// The most clusters [`Herc`]'s gap statistic may choose, unless set.
const HERC_MAX_CLUSTERS: usize = 10;

/// Hierarchical Equal Risk Contribution (Raffinot, 2018), as riskfolio-lib implements it with
/// the variance as the risk measure.
///
/// 1. **Cluster.** Assets are clustered on the correlation distance `sqrt((1 − ρ) / 2)` with
///    the [linkage](Herc::linkage), as for [`Hrp::cluster_order`](crate::Hrp::cluster_order).
/// 2. **Cut.** The hierarchy is cut into `k` clusters: [`Herc::clusters`] if set, otherwise
///    the number chosen by the two-difference gap statistic, as in riskfolio-lib.
/// 3. **Split down the tree.** Each of the `k − 1` merges above the cut splits its weight
///    between its two branches in inverse proportion to their risk. A branch's risk is the
///    sum of the variances of the clusters under it, each cluster's being that of its own
///    inverse-variance portfolio. The left branch gets `α = 1 − R₁ / (R₁ + R₂)`.
/// 4. **Within clusters.** Each cluster's weight is shared by inverse variance.
///
/// The defaults match riskfolio-lib's `HCPortfolio.optimization(model="HERC")`: single
/// linkage, and the number of clusters chosen by the gap statistic from at most 10.
///
/// Unlike [`Hrp`](crate::Hrp), which bisects the ordered list of assets at its midpoint, HERC
/// splits where the tree branches, so similar assets are never separated and the result doesn't
/// depend on the order of the input columns. Results match riskfolio-lib's
/// `HCPortfolio.optimization(model="HERC", rm="MV")` up to floating-point rounding.
///
/// Both hold except when merges tie in distance at the cut, for example when assets are
/// duplicated. The cut is then made after exactly `n − k` merges, taking tied merges in the
/// order the clustering found them, which depends on column order. riskfolio-lib instead takes
/// the `k − 1` highest merges in the order of an unstable sort, and builds the clusters with
/// SciPy's `fcluster`, which can return fewer than `k` clusters at a tie, so its weights can
/// differ there.
///
/// HERC never inverts the covariance matrix, so it works when Σ is singular, and weights are
/// never negative, and sum to 1. Two branches that both have zero risk split their weight
/// evenly.
///
/// [Shrinkage and regularization](Herc::covariance) adjust the cluster risks and the
/// inverse-variance weights within clusters, but not the correlations the hierarchy is built
/// on, so the clusters, and the number the gap statistic chooses, don't change. That's what
/// riskfolio-lib does with `method_cov="shrunk"`, and results match it up to floating-point
/// rounding.
///
/// # Errors
///
/// * [`CutupError::InvalidConfig`] if the number of clusters is 0 or more than the number of
///   assets, or, when the number isn't set, the most clusters is 0; or if the shrinkage is
///   outside `[0, 1]`, the regularization is negative or not finite, or the half-life, decay
///   or threshold of the covariance's estimate is invalid.
/// * [`CutupError::NotSupported`] for
///   [Ledoit-Wolf shrinkage](crate::CovarianceConfig::ledoit_wolf) of an exponentially weighted
///   covariance, a semicovariance or a [given covariance](crate::CovarianceConfig::matrix): its
///   intensity is for the sample covariance.
/// * [`CutupError::DimensionMismatch`], with the field `covariance`, if a
///   [given covariance](crate::CovarianceConfig::matrix) doesn't have one row per asset.
/// * [`CutupError::ZeroVariance`] if any asset's returns have zero variance, even with
///   shrinkage or regularization: a constant asset has no correlation to cluster on.
/// * [`CutupError::NonFiniteCovariance`] if a variance is below about 1e-292,
///   `f64::MIN_POSITIVE / f64::EPSILON`, too small to compute correlations from accurately.
///
/// # Example
///
/// ```
/// use cutup::{Herc, InverseVariance, Returns};
///
/// // Assets 0 and 2 move together, as do 1 and 3.
/// let returns = [
///      [ 0.010,  0.020,  0.011,  0.019],
///      [-0.010,  0.010, -0.012,  0.012],
///      [ 0.020, -0.020,  0.018, -0.021],
///      [-0.015, -0.010, -0.014, -0.009],
/// ];
/// let data = Returns::new(&returns)?;
/// let weights = data.allocate(&Herc::default().clusters(2))?;
///
/// // With two clusters, {0, 2} and {1, 3}, each pair is weighted by inverse variance.
/// let inverse_variance = data.allocate(&InverseVariance)?;
/// let ratio = |a: usize, b: usize| weights[a] / weights[b];
/// assert!((ratio(0, 2) - inverse_variance[0] / inverse_variance[2]).abs() < 1e-12);
/// assert!((ratio(1, 3) - inverse_variance[1] / inverse_variance[3]).abs() < 1e-12);
/// # Ok::<(), cutup::CutupError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS), ts(as = "serde_impl::Wire"))]
#[non_exhaustive]
#[must_use]
pub struct Herc {
    linkage: Linkage,
    clusters: Option<usize>,
    max_clusters: usize,
    covariance: CovarianceConfig,
}

impl Default for Herc {
    fn default() -> Self {
        Self {
            linkage: Linkage::default(),
            clusters: None,
            max_clusters: HERC_MAX_CLUSTERS,
            covariance: CovarianceConfig::default(),
        }
    }
}

impl Herc {
    /// Sets how the distance between clusters is measured when building the hierarchy.
    /// Defaults to [`Linkage::Single`].
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{Herc, InverseVariance, Linkage, Returns};
    ///
    /// // Assets 2 and 3 move together. Asset 1 is closer than 0 to the pair's nearer member,
    /// // and 0 closer than 1 to its farther one.
    /// let returns = [
    ///     [ 0.010, -0.020,  0.005,  0.001],
    ///     [-0.004,  0.015,  0.002,  0.003],
    ///     [ 0.007,  0.003, -0.006, -0.004],
    ///     [ 0.002, -0.001,  0.004,  0.006],
    ///     [-0.003,  0.006,  0.001, -0.002],
    /// ];
    /// let data = Returns::new(&returns)?;
    /// let iv = data.allocate(&InverseVariance)?;
    /// assert_eq!(Herc::default(), Herc::default().linkage(Linkage::Single));
    ///
    /// // Cut into two clusters, single linkage joins 1 to the pair and complete linkage joins
    /// // 0, and a cluster is shared by inverse variance.
    /// let single = data.allocate(&Herc::default().clusters(2))?;
    /// assert!((single[1] / single[2] - iv[1] / iv[2]).abs() < 1e-12);
    /// let complete = data.allocate(&Herc::default().linkage(Linkage::Complete).clusters(2))?;
    /// assert!((complete[0] / complete[2] - iv[0] / iv[2]).abs() < 1e-12);
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn linkage(mut self, linkage: Linkage) -> Self {
        self.linkage = linkage;
        self
    }

    /// Cuts the hierarchy into `clusters` clusters, from 1 to the number of assets, instead
    /// of choosing the number.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{CutupError, Herc, InverseVariance, Returns};
    ///
    /// let returns = [
    ///      [ 0.010,  0.020,  0.011,  0.019],
    ///      [-0.010,  0.010, -0.012,  0.012],
    ///      [ 0.020, -0.020,  0.018, -0.021],
    ///      [-0.015, -0.010, -0.014, -0.009],
    /// ];
    /// let data = Returns::new(&returns)?;
    ///
    /// // One cluster has nothing to split between, so it's shared by inverse variance.
    /// let one = data.allocate(&Herc::default().clusters(1))?;
    /// let inverse_variance = data.allocate(&InverseVariance)?;
    /// assert!(one.iter().zip(inverse_variance.iter()).all(|(a, b)| (a - b).abs() < 1e-12));
    ///
    /// let too_many = data.allocate(&Herc::default().clusters(5));
    /// assert_eq!(too_many, Err(CutupError::InvalidConfig { field: "clusters", value: 5.0 }));
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn clusters(mut self, clusters: usize) -> Self {
        self.clusters = Some(clusters);
        self
    }

    /// Sets the most clusters the gap statistic may choose, at least 1. Defaults to 10. It
    /// also never chooses more than `√n` for `n` assets.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{CutupError, Herc, Returns};
    ///
    /// // Assets 0 and 2 move together, as do 1 and 3.
    /// let returns = [
    ///      [ 0.010,  0.020,  0.011,  0.019],
    ///      [-0.010,  0.010, -0.012,  0.012],
    ///      [ 0.020, -0.020,  0.018, -0.021],
    ///      [-0.015, -0.010, -0.014, -0.009],
    /// ];
    /// let data = Returns::new(&returns)?;
    ///
    /// // The gap statistic finds the two pairs, and a limit of 1 keeps them together.
    /// let chosen = data.allocate(&Herc::default())?;
    /// assert_eq!(chosen, data.allocate(&Herc::default().clusters(2))?);
    /// let limited = data.allocate(&Herc::default().max_clusters(1))?;
    /// assert_eq!(limited, data.allocate(&Herc::default().clusters(1))?);
    ///
    /// let none = data.allocate(&Herc::default().max_clusters(0));
    /// assert_eq!(none, Err(CutupError::InvalidConfig { field: "max_clusters", value: 0.0 }));
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn max_clusters(mut self, max_clusters: usize) -> Self {
        self.max_clusters = max_clusters;
        self
    }

    covariance_setters!(Herc, "Herc::default()");
}

impl Allocation for Herc {
    fn allocate(&self, data: &Returns) -> Result<Weights, CutupError> {
        data.herc(
            self.linkage,
            self.clusters,
            self.max_clusters,
            &self.covariance,
        )
    }

    fn solve(&self, data: &Returns, _: &mut Context<'_>) -> Result<Solution, CutupError> {
        Ok(Solution::rule(self.allocate(data)?))
    }
}

impl Returns {
    /// The HERC weights, for [`Herc`]. The hierarchy and the cut are built on the sample
    /// correlations, and `covariance` adjusts only the variances that split the weight.
    fn herc(
        &self,
        linkage: Linkage,
        clusters: Option<usize>,
        max_clusters: usize,
        covariance: &CovarianceConfig,
    ) -> Result<Weights, CutupError> {
        let n = self.cov_matrix.ncols();
        if let Some(k) = clusters.filter(|k| !(1..=n).contains(k)) {
            return Err(CutupError::InvalidConfig {
                field: "clusters",
                value: k as f64,
            });
        }
        if clusters.is_none() && max_clusters == 0 {
            return Err(CutupError::InvalidConfig {
                field: "max_clusters",
                value: 0.0,
            });
        }
        covariance.validate()?;
        // Shrinkage would give a constant asset a variance, but not a correlation to cluster
        // on, so this comes before adjusting the covariance.
        if let Some(asset) = self.find_zero_variance() {
            return Err(self.zero_variance(asset));
        }
        let distance = self.correlation_distance()?;
        let cov = summable(self.adjusted_covariance(covariance)?);
        let hierarchy = cluster::hierarchy(&distance, linkage);
        let k = clusters.unwrap_or_else(|| hierarchy.cluster_count(&distance, max_clusters));

        // Each cluster below the cut, by the node that formed it.
        let clusters = hierarchy.cut(k);
        let mut risk = vec![0.0; 2 * n - 1];
        for (node, members) in &clusters {
            // On singular data rounding can leave a variance slightly below zero, which would
            // push α outside [0, 1].
            risk[*node] = cluster_variance(&cov, members).max(0.0);
        }
        // The last k − 1 merges are the ones above the cut. A node's children always have
        // lower ids, so one pass up sums each branch's risk and one pass down splits weight.
        let top = 2 * n - k..2 * n - 1;
        for node in top.clone() {
            let (left, right) = hierarchy.children(node);
            risk[node] = risk[left] + risk[right];
        }
        let mut branch_weight = vec![0.0; 2 * n - 1];
        branch_weight[2 * n - 2] = 1.0;
        for node in top.rev() {
            let (left, right) = hierarchy.children(node);
            let alpha = match risk[left] + risk[right] {
                total if total > 0.0 => 1.0 - risk[left] / total,
                _ => 0.5,
            };
            branch_weight[left] = branch_weight[node] * alpha;
            branch_weight[right] = branch_weight[node] * (1.0 - alpha);
        }

        let mut weights = vec![0.0; n];
        for (node, members) in &clusters {
            let within = inverse_variance_weights(&cov, members);
            for (&i, w) in members.iter().zip(within) {
                weights[i] = branch_weight[*node] * w;
            }
        }
        Ok(self.weights(weights))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{assert_weights_close, collinear_returns, two_block_returns};
    use crate::{Hrp, InverseVariance};
    use nalgebra::{DMatrix, dmatrix};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn test_herc_with_one_cluster_is_inverse_variance() {
        let allocator = Returns::returns_matrix(two_block_returns()).unwrap();
        let herc = Herc::default().clusters(1);
        assert_weights_close(
            &allocator.allocate(&herc).unwrap(),
            &allocator.allocate(&InverseVariance).unwrap(),
            1e-15,
        );
    }

    #[test]
    fn test_herc_splits_between_blocks_by_risk() {
        let allocator = Returns::returns_matrix(two_block_returns()).unwrap();
        let weights = allocator.allocate(&Herc::default().clusters(2)).unwrap();
        let (a, b) = ([0, 2, 4], [1, 3]);
        let (risk_a, risk_b) = (
            cluster_variance(&allocator.cov_matrix, &a),
            cluster_variance(&allocator.cov_matrix, &b),
        );
        let weight_a: f64 = a.iter().map(|&i| weights[i]).sum();
        assert!((weight_a - risk_b / (risk_a + risk_b)).abs() < 1e-12);
        // Within a block, inverse variance.
        let iv = allocator.allocate(&InverseVariance).unwrap();
        assert!((weights[0] / weights[4] - iv[0] / iv[4]).abs() < 1e-12);
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_herc_chooses_the_blocks() {
        let allocator = Returns::returns_matrix(two_block_returns()).unwrap();
        let herc = Herc::default().clusters(2);
        assert_eq!(
            allocator.allocate(&Herc::default()),
            allocator.allocate(&herc)
        );
    }

    #[test]
    fn test_herc_two_assets_is_inverse_variance() {
        let allocator = Returns::returns_matrix(collinear_returns()).unwrap();
        let iv = allocator.allocate(&InverseVariance).unwrap();
        for clusters in [1, 2] {
            let herc = Herc::default().clusters(clusters);
            assert_weights_close(&allocator.allocate(&herc).unwrap(), &iv, 1e-15);
        }
        assert_weights_close(&allocator.allocate(&Herc::default()).unwrap(), &iv, 1e-15);
    }

    #[test]
    fn test_hierarchical_weights_on_variances_near_the_smallest_normal() {
        // A diagonal covariance gives the same weights at any scale, but near 1e-308 the
        // inverses of the variances summed past f64::MAX, which left every weight 0.
        let data = Returns::returns_matrix(two_block_returns()).unwrap();
        let ratios = [1.0, 2.0, 1.0, 2.0, 1.0];
        let methods = |scale: f64| -> Vec<Box<dyn Allocation>> {
            let diagonal =
                DMatrix::from_fn(5, 5, |i, j| if i == j { ratios[i] * scale } else { 0.0 });
            let given = CovarianceConfig::matrix_flat(diagonal.as_slice(), 5).unwrap();
            vec![
                Box::new(Hrp::default().covariance(given.clone())),
                Box::new(Herc::default().covariance(given.clone())),
                Box::new(Herc::default().clusters(5).covariance(given)),
            ]
        };
        // Uncorrelated, so HRP is inverse variance.
        let inverse_variance = Weights::from(vec![0.25, 0.125, 0.25, 0.125, 0.25]);
        let at_one: Vec<Weights> = methods(1.0)
            .iter()
            .map(|method| data.allocate(method.as_ref()).unwrap())
            .collect();
        assert_weights_close(&at_one[0], &inverse_variance, 1e-15);
        for scale in [1.4e-308, 1e-307, 1e-300] {
            for (method, want) in methods(scale).iter().zip(&at_one) {
                let weights = data.allocate(method.as_ref()).unwrap();
                assert_weights_close(&weights, want, 1e-12);
            }
        }
        // As the fuzzer found it: every return is above the threshold, so the semicovariance is
        // 0, and regularization leaves it at 1.4e-308 · I.
        let tiny = CovarianceConfig::semicovariance_below(-1.2e193).regularization(1.4e-308);
        let equal = data.allocate(&crate::EqualWeight).unwrap();
        for method in [
            Box::new(Hrp::default().covariance(tiny.clone())) as Box<dyn Allocation>,
            Box::new(Herc::default().covariance(tiny)),
        ] {
            assert_weights_close(&data.allocate(method.as_ref()).unwrap(), &equal, 1e-12);
        }
    }

    #[test]
    fn test_hierarchical_weights_on_variances_near_the_largest() {
        // Regularized by 1e308, every variance is about that, and two of them sum past
        // f64::MAX. With one risk infinite, HRP's first half took all of the weight, as did one
        // of HERC's branches; with both, further up HERC's tree, the split was NaN.
        let data = Returns::returns_matrix(two_block_returns()).unwrap();
        let methods = |epsilon: f64| -> Vec<Box<dyn Allocation>> {
            vec![
                Box::new(Hrp::default().regularization(epsilon)),
                Box::new(Herc::default().regularization(epsilon)),
                Box::new(Herc::default().clusters(3).regularization(epsilon)),
                Box::new(Herc::default().clusters(5).regularization(epsilon)),
            ]
        };
        // The same as at 1e300, where the returns' own variances are as far below rounding.
        for epsilon in [6e307, 1e308, 1.7e308] {
            for (method, large) in methods(epsilon).iter().zip(methods(1e300)) {
                let weights = data.allocate(method.as_ref()).unwrap();
                let want = data.allocate(large.as_ref()).unwrap();
                assert_weights_close(&weights, &want, 1e-15);
            }
        }
        // Uncorrelated with equal variances, so HRP is equal weights.
        let hrp = data.allocate(&Hrp::default().regularization(1e308));
        assert_weights_close(&hrp.unwrap(), &Weights::from(vec![0.2; 5]), 1e-15);
    }

    #[test]
    fn test_herc_when_shrinkage_leaves_a_variance_of_zero() {
        // Shrinking by 1e-30 toward a mean variance near 1e-300 underflows, so the asset given
        // a variance of 0 keeps it, and the inverse-variance weights within its cluster were
        // 0 / 0. In the limit of 1 / σ² it takes its cluster's weight.
        let data = Returns::returns_matrix(two_block_returns()).unwrap();
        let mut diagonal = DMatrix::from_diagonal_element(5, 5, 1e-300);
        diagonal[(1, 1)] = 0.0;
        let given = CovarianceConfig::matrix_flat(diagonal.as_slice(), 5)
            .unwrap()
            .shrinkage(1e-30);
        for herc in [Herc::default(), Herc::default().clusters(1)] {
            let weights = data.allocate(&herc.covariance(given.clone())).unwrap();
            assert!(weights.iter().all(|w| w.is_finite()), "{weights:?}");
            assert!(
                (weights.iter().sum::<f64>() - 1.0).abs() < 1e-12,
                "{weights:?}"
            );
        }
        let one = data
            .allocate(&Herc::default().clusters(1).covariance(given))
            .unwrap();
        assert_weights_close(&one, &Weights::from(vec![0.0, 1.0, 0.0, 0.0, 0.0]), 1e-15);
    }

    #[test]
    fn test_herc_hedged_pair_splits_evenly() {
        // Each cluster is a perfectly hedged pair with zero variance.
        let returns = dmatrix![
            0.01, -0.01, 0.02, -0.02;
            -0.02, 0.02, 0.01, -0.01;
            0.015, -0.015, -0.01, 0.01
        ];
        let allocator = Returns::returns_matrix(returns).unwrap();
        let herc = Herc::default().clusters(4);
        let weights = allocator.allocate(&herc).unwrap();
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(weights.iter().all(|&w| w >= 0.0));
    }

    #[test]
    fn test_herc_two_clusters_with_no_variance_split_evenly() {
        // Assets 0 and 1 move together, as do 2 and 3, so each pair is one of two clusters. By
        // the covariance given, each pair is a perfect hedge instead, and neither cluster has
        // any variance to split by: each takes half of the weight, and each asset a quarter.
        let returns = dmatrix![
            0.01, 0.011, -0.02, -0.019;
            -0.02, -0.021, 0.01, 0.012;
            0.015, 0.014, 0.005, 0.004;
            -0.005, -0.004, -0.015, -0.016
        ];
        let allocator = Returns::returns_matrix(returns).unwrap();
        let distance = allocator.correlation_distance().unwrap();
        let clusters = cluster::hierarchy(&distance, Linkage::Single).cut(2);
        assert_eq!(clusters, [(4, vec![0, 1]), (5, vec![2, 3])]);
        let hedged = CovarianceConfig::matrix(&[
            [1.0, -1.0, 0.0, 0.0],
            [-1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -1.0],
            [0.0, 0.0, -1.0, 1.0],
        ])
        .unwrap();
        let weights = allocator
            .allocate(&Herc::default().clusters(2).covariance(hedged))
            .unwrap();
        assert_eq!(weights.as_slice(), [0.25; 4]);
    }

    #[test]
    fn test_herc_rejects_invalid_config() {
        let allocator = Returns::returns_matrix(two_block_returns()).unwrap();
        for clusters in [0, 6] {
            assert_eq!(
                allocator.allocate(&Herc::default().clusters(clusters)),
                Err(CutupError::InvalidConfig {
                    field: "clusters",
                    value: clusters as f64
                })
            );
        }
        // max_clusters only limits the gap statistic, so it's ignored when clusters is set.
        let fixed = Herc::default().clusters(2).max_clusters(0);
        assert!(allocator.allocate(&fixed).is_ok());
        assert_eq!(
            allocator.allocate(&Herc::default().max_clusters(0)),
            Err(CutupError::InvalidConfig {
                field: "max_clusters",
                value: 0.0
            })
        );
        let returns = dmatrix![0.01, 0.0, 0.02; -0.02, 0.0, 0.01; 0.03, 0.0, -0.01];
        assert_eq!(
            Returns::returns_matrix(returns)
                .unwrap()
                .allocate(&Herc::default()),
            Err(CutupError::ZeroVariance {
                column: 1,
                asset: "1".into()
            })
        );
    }

    #[test]
    fn test_hierarchical_covariance_errors() {
        // Shrinkage gives a constant asset a variance, but it still has no correlation to
        // cluster on.
        let returns = dmatrix![0.01, 0.0, 0.02; -0.02, 0.0, 0.01; 0.03, 0.0, -0.01];
        let allocator = Returns::returns_matrix(returns).unwrap();
        assert_eq!(
            allocator.allocate(&Hrp::default().shrinkage(0.5)),
            Err(CutupError::ZeroVariance {
                column: 1,
                asset: "1".into()
            })
        );
        assert_eq!(
            allocator.allocate(&Herc::default().regularization(1e-6)),
            Err(CutupError::ZeroVariance {
                column: 1,
                asset: "1".into()
            })
        );
        // Even when every asset is constant, which shrinkage alone can't fix.
        let constant = Returns::returns_matrix(dmatrix![0.0, 0.0; 0.0, 0.0]).unwrap();
        assert_eq!(
            constant.allocate(&Hrp::default().shrinkage(0.5)),
            Err(CutupError::ZeroVariance {
                column: 0,
                asset: "0".into()
            })
        );
        assert_eq!(
            constant.allocate(&Herc::default().shrinkage(0.5)),
            Err(CutupError::ZeroVariance {
                column: 0,
                asset: "0".into()
            })
        );

        let allocator = Returns::returns_matrix(two_block_returns()).unwrap();
        let invalid = Err(CutupError::InvalidConfig {
            field: "shrinkage",
            value: 1.5,
        });
        assert_eq!(allocator.allocate(&Hrp::default().shrinkage(1.5)), invalid);
        assert_eq!(allocator.allocate(&Herc::default().shrinkage(1.5)), invalid);
        let negative = Err(CutupError::InvalidConfig {
            field: "regularization",
            value: -1e-6,
        });
        assert_eq!(
            allocator.allocate(&Hrp::default().regularization(-1e-6)),
            negative
        );
        assert_eq!(
            allocator.allocate(&Herc::default().regularization(-1e-6)),
            negative
        );
        // The settings are checked before the data, so a constant asset doesn't hide them.
        let constant =
            Returns::returns_matrix(dmatrix![0.01, 0.0, 0.02; -0.02, 0.0, 0.01; 0.03, 0.0, -0.01])
                .unwrap();
        assert_eq!(constant.allocate(&Hrp::default().shrinkage(1.5)), invalid);
        assert_eq!(constant.allocate(&Herc::default().shrinkage(1.5)), invalid);
        // The number of clusters is checked first.
        assert_eq!(
            allocator.allocate(&Herc::default().clusters(0).shrinkage(1.5)),
            Err(CutupError::InvalidConfig {
                field: "clusters",
                value: 0.0
            })
        );
    }

    #[test]
    fn test_hierarchical_covariance_changes_only_the_risk_split() {
        let allocator = Returns::returns_matrix(two_block_returns()).unwrap();
        let shrunk = allocator
            .adjusted_covariance(&CovarianceConfig::default().shrinkage(0.4))
            .unwrap();
        let weights = allocator
            .allocate(&Herc::default().clusters(2).shrinkage(0.4))
            .unwrap();
        // The same blocks as without shrinkage, split by their shrunk risk.
        let (a, b) = ([0, 2, 4], [1, 3]);
        let (risk_a, risk_b) = (cluster_variance(&shrunk, &a), cluster_variance(&shrunk, &b));
        let weight_a: f64 = a.iter().map(|&i| weights[i]).sum();
        assert!((weight_a - risk_b / (risk_a + risk_b)).abs() < 1e-12);
        let within = inverse_variance_weights(&shrunk, &a);
        assert!((weights[0] / weights[4] - within[0] / within[2]).abs() < 1e-12);
        assert_ne!(
            weights,
            allocator.allocate(&Herc::default().clusters(2)).unwrap()
        );
    }
}
