//! Weight bounds: each asset's, and the groups' limits on their totals, resolved against the
//! assets.

use crate::problem::{self, Constraints, Origin};
use crate::solver::active_set;
use crate::{Asset, CutupError, PerAsset, asset};
use nalgebra::{DMatrix, DVector};

#[cfg(feature = "serde")]
mod serde_impl;

/// Lower and upper limits on each asset's weight, for
/// [`MinVariance::bounds`](crate::MinVariance::bounds),
/// [`MeanVariance::bounds`](crate::MeanVariance::bounds),
/// [`MinCvar::bounds`](crate::MinCvar::bounds), [`MinMad::bounds`](crate::MinMad::bounds) and
/// [`MinCdar::bounds`](crate::MinCdar::bounds).
///
/// Lower bounds must be finite and nonnegative, and each upper bound at least its lower bound.
/// An upper bound of `f64::INFINITY` means no cap. The default, `0 ≤ w` with no cap, is the
/// plain long-only constraint.
///
/// Caps that sum to just under 1, or floors to just over, by at most `1e-12`, are taken as
/// rounding: ten caps of 0.1 sum to 0.9999999999999999. No portfolio meets such bounds
/// exactly, so they're rescaled to sum to 1, which moves each by at most `1e-12` of itself.
///
/// [Groups](WeightBounds::group) limit the total weight of several assets at once, such as
/// every ad channel on one platform, or every signal from one source. A
/// [named group](WeightBounds::named_group) goes by its name in errors.
///
/// ```
/// use cutup::{MinVariance, Returns, WeightBounds};
///
/// // No asset above 30%.
/// let capped = WeightBounds::uniform(0.0, 0.3);
///
/// // At least 5% in each of three assets, and at most 50% in the first.
/// let mixed = WeightBounds::per_asset(vec![0.05; 3], vec![0.5, 1.0, 1.0]);
///
/// // No asset above 40%, except between 10% and 60% in C.
/// let labeled = WeightBounds::uniform(0.0, 0.4).asset("C", 0.1, 0.6);
///
/// // No channel above 30%, search at most 40% together, and the last two columns at least 20%.
/// let grouped = WeightBounds::uniform(0.0, 0.3)
///     .group(["search", "shopping"], 0.0, 0.4)
///     .group([5, 6], 0.2, 1.0);
///
/// let data = Returns::new(&[
///      [ 0.010, -0.020,  0.005],
///      [-0.004,  0.015,  0.002],
///      [ 0.007,  0.003, -0.006],
///      [ 0.002, -0.001,  0.004],
///      [-0.003,  0.006,  0.001],
/// ])?
/// .labeled(["A", "B", "C"])?;
/// let weights = data.allocate(&MinVariance::default().bounds(labeled))?;
/// // Unbounded, A would take 43%.
/// assert!((weights["A"] - 0.4).abs() < 1e-12);
/// assert!((0.1..=0.6).contains(&weights["C"]));
/// # Ok::<(), cutup::CutupError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS), ts(as = "serde_impl::Wire"))]
#[must_use]
pub struct WeightBounds {
    lower: Limit,
    upper: Limit,
    assets: Vec<(Asset, f64, f64)>,
    groups: Vec<Group>,
}

/// A group's limits on its members' total weight, with the name it was given, if any.
#[derive(Debug, Clone, PartialEq)]
struct Group {
    name: Option<String>,
    members: Vec<Asset>,
    lower: f64,
    upper: f64,
}

/// What a report calls the constraints of [`WeightBounds`], from [`WeightBounds::names`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Names {
    /// Each group's name, in the order the groups were added: the one it was given, or its
    /// members' labels in column order joined with `" + "`, numbered where that's taken.
    pub(crate) groups: Vec<String>,
    /// Each asset's cap as the bounds give it, infinite for none: before
    /// [resolving](WeightBounds::resolve) lowers it to what the other assets' floors leave of
    /// the budget, which is no cap of the asset's own.
    pub(crate) caps: DVector<f64>,
}

/// One side of [`WeightBounds`].
#[derive(Debug, Clone, PartialEq)]
enum Limit {
    Uniform(f64),
    PerAsset(PerAsset),
}

impl Limit {
    fn resolve(&self, field: &'static str, labels: &[String]) -> Result<DVector<f64>, CutupError> {
        let n = labels.len();
        match self {
            Limit::Uniform(value) => Ok(DVector::from_element(n, *value)),
            Limit::PerAsset(values) => {
                let values = values.resolve(field, labels, None)?;
                Ok(DVector::from_vec(values))
            }
        }
    }
}

impl Default for WeightBounds {
    fn default() -> Self {
        Self::uniform(0.0, f64::INFINITY)
    }
}

impl WeightBounds {
    /// The same bounds `lower ≤ wᵢ ≤ upper` for every asset.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{MinVariance, Returns, WeightBounds};
    ///
    /// let data = Returns::new(&[
    ///      [ 0.010, -0.020,  0.005],
    ///      [-0.004,  0.015,  0.002],
    ///      [ 0.007,  0.003, -0.006],
    ///      [ 0.002, -0.001,  0.004],
    ///      [-0.003,  0.006,  0.001],
    /// ])?;
    /// let free = data.allocate(&MinVariance::default())?;
    /// let capped = data.allocate(&MinVariance::default().bounds(WeightBounds::uniform(0.0, 0.4)))?;
    ///
    /// // The first asset is above the cap without it, and held to it with it.
    /// assert!(free[0] > 0.4);
    /// assert!((capped[0] - 0.4).abs() < 1e-12);
    /// assert!(capped.iter().all(|&w| w <= 0.4 + 1e-12));
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn uniform(lower: f64, upper: f64) -> Self {
        Self {
            lower: Limit::Uniform(lower),
            upper: Limit::Uniform(upper),
            assets: Vec::new(),
            groups: Vec::new(),
        }
    }

    /// Bounds `lower[i] ≤ wᵢ ≤ upper[i]` for each asset `i`: [`PerAsset`] values, in column
    /// order or by asset, with a value for every asset.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{MinVariance, Returns, WeightBounds};
    ///
    /// let data = Returns::new(&[
    ///      [ 0.010, -0.020,  0.005],
    ///      [-0.004,  0.015,  0.002],
    ///      [ 0.007,  0.003, -0.006],
    ///      [ 0.002, -0.001,  0.004],
    ///      [-0.003,  0.006,  0.001],
    /// ])?
    /// .labeled(["A", "B", "C"])?;
    /// let in_order = WeightBounds::per_asset(vec![0.05; 3], vec![0.4, 1.0, 1.0]);
    /// let by_label = WeightBounds::per_asset(
    ///     [("C", 0.05), ("B", 0.05), ("A", 0.05)],
    ///     [("C", 1.0), ("B", 1.0), ("A", 0.4)],
    /// );
    ///
    /// let weights = data.allocate(&MinVariance::default().bounds(in_order))?;
    /// assert_eq!(weights, data.allocate(&MinVariance::default().bounds(by_label))?);
    /// assert!((weights["A"] - 0.4).abs() < 1e-12);
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn per_asset(lower: impl Into<PerAsset>, upper: impl Into<PerAsset>) -> Self {
        Self {
            lower: Limit::PerAsset(lower.into()),
            upper: Limit::PerAsset(upper.into()),
            assets: Vec::new(),
            groups: Vec::new(),
        }
    }

    /// Bounds `lower ≤ w ≤ upper` for `asset`, by label or by column, in place of its other
    /// bounds. Setting the same asset again replaces them.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{MinVariance, Returns, WeightBounds};
    ///
    /// let data = Returns::new(&[
    ///      [ 0.010, -0.020,  0.005],
    ///      [-0.004,  0.015,  0.002],
    ///      [ 0.007,  0.003, -0.006],
    ///      [ 0.002, -0.001,  0.004],
    ///      [-0.003,  0.006,  0.001],
    /// ])?
    /// .labeled(["A", "B", "C"])?;
    /// let min_variance = |bounds| data.allocate(&MinVariance::default().bounds(bounds));
    ///
    /// // A's own cap of 50% replaces the 40% for all, so A can go past 40%.
    /// let loose = min_variance(WeightBounds::uniform(0.0, 0.4).asset("A", 0.0, 0.5))?;
    /// assert!(loose["A"] > 0.4);
    ///
    /// // Setting A again replaces its 50% with 40%.
    /// let reset = WeightBounds::uniform(0.0, 0.4).asset("A", 0.0, 0.5).asset("A", 0.0, 0.4);
    /// assert_eq!(min_variance(reset)?, min_variance(WeightBounds::uniform(0.0, 0.4))?);
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn asset(mut self, asset: impl Into<Asset>, lower: f64, upper: f64) -> Self {
        self.assets.push((asset.into(), lower, upper));
        self
    }

    /// Limits `lower ≤ Σᵢ wᵢ ≤ upper` on the total weight of the assets `members`, by label or
    /// by column, on top of each asset's own bounds. Groups may overlap, and an asset listed
    /// twice in one counts once. An upper limit of `f64::INFINITY` means no cap.
    ///
    /// Like the bounds, a group's limits within `1e-12` of what its members can hold together
    /// are taken as rounding. A group holds to the rounding of its sum, as the weights sum to
    /// 1 to theirs.
    ///
    /// Groups are supported by [`MinVariance`](crate::MinVariance), by every
    /// [`MeanVariance`](crate::MeanVariance) objective, with or without rebalancing, by
    /// [`Returns::frontier`](crate::Returns::frontier), and by [`MinCvar`](crate::MinCvar),
    /// [`MinMad`](crate::MinMad) and [`MinCdar`](crate::MinCdar).
    ///
    /// # Errors
    ///
    /// When the bounds are used:
    ///
    /// * [`CutupError::InvalidConfig`] if `members` is empty, `lower` isn't finite and
    ///   nonnegative, or `upper` is NaN or below `lower`.
    /// * [`CutupError::UnknownAsset`] if a member isn't one of the assets.
    /// * [`CutupError::InfeasibleGroups`] naming the group, by its members' labels in column
    ///   order, joined with `" + "`, if no portfolio summing to 1 within the bounds meets it, or
    ///   with no name if each group can be met but not all at once.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{CutupError, MinVariance, Returns, WeightBounds};
    ///
    /// let data = Returns::new(&[
    ///      [ 0.010, -0.020,  0.005],
    ///      [-0.004,  0.015,  0.002],
    ///      [ 0.007,  0.003, -0.006],
    ///      [ 0.002, -0.001,  0.004],
    ///      [-0.003,  0.006,  0.001],
    /// ])?
    /// .labeled(["A", "B", "C"])?;
    /// let min_variance = |bounds| data.allocate(&MinVariance::default().bounds(bounds));
    ///
    /// // Unbounded, A and C would take 78% together.
    /// let weights = min_variance(WeightBounds::default().group(["A", "C"], 0.0, 0.6))?;
    /// assert!((weights["A"] + weights["C"] - 0.6).abs() < 1e-12);
    ///
    /// // With C at most 60%, A and B hold at least 40%, so they can't stay within 30%.
    /// let infeasible = WeightBounds::uniform(0.0, 0.6).group(["A", "B"], 0.0, 0.3);
    /// assert_eq!(
    ///     min_variance(infeasible),
    ///     Err(CutupError::InfeasibleGroups { group: Some("A + B".into()) }),
    /// );
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn group<A: Into<Asset>>(
        mut self,
        members: impl IntoIterator<Item = A>,
        lower: f64,
        upper: f64,
    ) -> Self {
        self.groups.push(Group {
            name: None,
            members: members.into_iter().map(Into::into).collect(),
            lower,
            upper,
        });
        self
    }

    /// A [group](WeightBounds::group) with a name, which errors call it by in place of its
    /// members' labels: a group of fifty assets reads as `paid`, and two groups of the same
    /// members can be told apart.
    ///
    /// # Errors
    ///
    /// When the bounds are used, as for [`group`](WeightBounds::group), and:
    ///
    /// * [`CutupError::InvalidConfig`] if `name` is empty.
    /// * [`CutupError::DuplicateConstraint`] if another group was given the same name.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{CutupError, MinVariance, Returns, WeightBounds};
    ///
    /// let data = Returns::new(&[
    ///      [ 0.010, -0.020,  0.005],
    ///      [-0.004,  0.015,  0.002],
    ///      [ 0.007,  0.003, -0.006],
    ///      [ 0.002, -0.001,  0.004],
    ///      [-0.003,  0.006,  0.001],
    /// ])?
    /// .labeled(["search", "social", "email"])?;
    /// let min_variance = |bounds| data.allocate(&MinVariance::default().bounds(bounds));
    ///
    /// // A name changes nothing about the limits.
    /// let paid = ["search", "social"];
    /// let named = WeightBounds::default().named_group("paid", paid, 0.0, 0.5);
    /// let unnamed = WeightBounds::default().group(paid, 0.0, 0.5);
    /// assert_eq!(min_variance(named)?, min_variance(unnamed)?);
    ///
    /// // With email at most 60%, the paid channels hold at least 40%, so they can't stay
    /// // within 30%. The error calls the group by its name.
    /// let infeasible = WeightBounds::uniform(0.0, 0.6).named_group("paid", paid, 0.0, 0.3);
    /// assert_eq!(
    ///     min_variance(infeasible),
    ///     Err(CutupError::InfeasibleGroups { group: Some("paid".into()) }),
    /// );
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn named_group<A: Into<Asset>>(
        mut self,
        name: impl Into<String>,
        members: impl IntoIterator<Item = A>,
        lower: f64,
        upper: f64,
    ) -> Self {
        self.groups.push(Group {
            name: Some(name.into()),
            members: members.into_iter().map(Into::into).collect(),
            lower,
            upper,
        });
        self
    }

    /// What a report calls these bounds' constraints, for the assets `labels`.
    ///
    /// A name that was given is never changed. A group without one goes by its members'
    /// labels, each once and in column order whatever order they were given in, joined with
    /// `" + "`. Where that's taken, by a given name or by an earlier group's, it gets ` (2)`,
    /// ` (3)` and so on: the first that's free, in the order the groups were added.
    ///
    /// # Errors
    ///
    /// As for [`WeightBounds::resolve`], which finds them first wherever a method resolves its
    /// bounds before it reports.
    pub(crate) fn names(&self, labels: &[String]) -> Result<Names, CutupError> {
        let mut caps = self.upper.resolve("upper_bound", labels)?;
        for (asset, _, upper) in &self.assets {
            caps[asset.resolve(labels)?] = *upper;
        }
        let mut taken: Vec<String> = self
            .groups
            .iter()
            .filter_map(|group| group.name.clone())
            .collect();
        let mut groups = Vec::with_capacity(self.groups.len());
        for group in &self.groups {
            if let Some(name) = &group.name {
                groups.push(name.clone());
                continue;
            }
            let mut member = vec![false; labels.len()];
            for asset in &group.members {
                member[asset.resolve(labels)?] = true;
            }
            let members: Vec<&str> = labels
                .iter()
                .zip(&member)
                .filter(|&(_, &member)| member)
                .map(|(label, _)| label.as_str())
                .collect();
            let derived = members.join(" + ");
            let mut name = derived.clone();
            let mut number = 1;
            while taken.contains(&name) {
                number += 1;
                name = format!("{derived} ({number})");
            }
            taken.push(name.clone());
            groups.push(name);
        }
        Ok(Names { groups, caps })
    }

    /// Checks the bounds for the assets `labels`, and returns them with each upper bound
    /// lowered to what the other assets' lower bounds leave room for, `1 − Σⱼ≠ᵢ lⱼ`. That
    /// doesn't change which portfolios are feasible, and makes every upper bound finite.
    pub(crate) fn resolve(&self, labels: &[String]) -> Result<active_set::Bounds, CutupError> {
        let n = labels.len();
        // Uniform bounds aren't any one asset's, so they're checked as settings.
        if let Limit::Uniform(l) = self.lower {
            if !(l.is_finite() && l >= 0.0) {
                return Err(CutupError::InvalidConfig {
                    field: "lower_bound",
                    value: l,
                });
            }
        }
        if let Limit::Uniform(u) = self.upper {
            let below = matches!(self.lower, Limit::Uniform(l) if u < l);
            if u.is_nan() || below {
                return Err(CutupError::InvalidConfig {
                    field: "upper_bound",
                    value: u,
                });
            }
        }
        let mut lower = self.lower.resolve("lower_bound", labels)?;
        let mut upper = self.upper.resolve("upper_bound", labels)?;
        for (asset, l, u) in &self.assets {
            let i = asset.resolve(labels)?;
            lower[i] = *l;
            upper[i] = *u;
        }
        asset::check_values("lower_bound", labels, lower.as_slice(), |l| {
            l.is_finite() && l >= 0.0
        })?;
        if let Some(i) = (0..n).find(|&i| upper[i].is_nan() || upper[i] < lower[i]) {
            return Err(asset::invalid_value("upper_bound", labels, i, upper[i]));
        }
        let (lower_sum, upper_sum) = (lower.sum(), upper.sum());
        // Within rounding of a budget of 1, as when ten caps of 0.1 sum to 0.9999999999999999.
        if lower_sum > 1.0 + 1e-12 || upper_sum < 1.0 - 1e-12 {
            return Err(CutupError::InfeasibleBounds {
                lower_sum,
                upper_sum,
            });
        }
        // Within rounding but short of the budget, no portfolio meets the bounds exactly, so
        // they're rescaled onto it, which moves each by at most 1e-12 of itself.
        let (lower, lower_sum) = if lower_sum > 1.0 {
            (lower / lower_sum, 1.0)
        } else {
            (lower, lower_sum)
        };
        let upper = if upper_sum < 1.0 {
            upper / upper_sum
        } else {
            upper
        };
        // Rounding can put that room a hair below lᵢ when the lower bounds sum to 1.
        let upper = DVector::from_fn(n, |i, _| {
            upper[i].min(1.0 - (lower_sum - lower[i])).max(lower[i])
        });
        let rows = self.rows(labels, &lower, &upper)?;
        Ok(active_set::Bounds { lower, upper, rows })
    }

    /// The groups as the solver's rows, for the assets `labels` within resolved `lower` and
    /// `upper` bounds: one column of `a` per group, 1 for each member, with the group's limits.
    /// A limit the bounds and the budget already meet, at or beyond the least or the most its
    /// members can hold in a portfolio summing to 1, is dropped, made infinite. Otherwise the
    /// solver could hold the group's total at it while holding every member at its bound
    /// too, and that row would depend on the others, leaving no unique step. A limit just
    /// past what the members can hold, within rounding, is moved onto it.
    fn rows(
        &self,
        labels: &[String],
        lower: &DVector<f64>,
        upper: &DVector<f64>,
    ) -> Result<active_set::Rows, CutupError> {
        let (n, r) = (labels.len(), self.groups.len());
        let mut a = DMatrix::zeros(n, r);
        let (mut row_lower, mut row_upper) = (DVector::zeros(r), DVector::zeros(r));
        // Every group is checked before any is found infeasible, so that a mistake in one
        // isn't hidden behind another that can't be met.
        for (j, group) in self.groups.iter().enumerate() {
            let (members, l, u) = (&group.members, group.lower, group.upper);
            if group.name.as_deref() == Some("") {
                return Err(CutupError::InvalidConfig {
                    field: "group_name",
                    value: 0.0,
                });
            }
            if members.is_empty() {
                return Err(CutupError::InvalidConfig {
                    field: "group",
                    value: 0.0,
                });
            }
            if !(l.is_finite() && l >= 0.0) {
                return Err(CutupError::InvalidConfig {
                    field: "group_lower_bound",
                    value: l,
                });
            }
            if u.is_nan() || u < l {
                return Err(CutupError::InvalidConfig {
                    field: "group_upper_bound",
                    value: u,
                });
            }
            for member in members {
                a[(member.resolve(labels)?, j)] = 1.0;
            }
        }
        // A name is given to one group only: the first that's given again is the error.
        let mut given: Vec<&str> = Vec::new();
        for name in self.groups.iter().filter_map(|group| group.name.as_deref()) {
            if given.contains(&name) {
                return Err(CutupError::DuplicateConstraint {
                    name: name.to_owned(),
                });
            }
            given.push(name);
        }
        for (j, group) in self.groups.iter().enumerate() {
            let (l, u) = (group.lower, group.upper);
            let (least, most) = group_range(a.column(j).as_slice(), lower, upper);
            // Within rounding of what the members can hold, as for the bounds' sums.
            if l > most + 1e-12 || u < least - 1e-12 {
                // By its name, or without one by its members' labels, in column order.
                let name = group.name.clone().unwrap_or_else(|| {
                    let members: Vec<&str> = (0..n)
                        .filter(|&i| a[(i, j)] != 0.0)
                        .map(|i| labels[i].as_str())
                        .collect();
                    members.join(" + ")
                });
                return Err(CutupError::InfeasibleGroups { group: Some(name) });
            }
            row_lower[j] = if l <= least {
                f64::NEG_INFINITY
            } else {
                l.min(most)
            };
            row_upper[j] = if u >= most {
                f64::INFINITY
            } else {
                u.max(least)
            };
        }
        Ok(active_set::Rows {
            a,
            lower: row_lower,
            upper: row_upper,
        })
    }
}

/// Resolved `bounds` as the problem form's constraints: each asset's bounds, and a row for each
/// group, labeled as the group it is, in the order they were added. A method adds its budget,
/// any target and its trading terms.
pub(crate) fn constraints(bounds: &active_set::Bounds) -> Constraints {
    let rows = &bounds.rows;
    let mut constraints = Constraints::bounds(bounds.lower.clone(), bounds.upper.clone());
    constraints.rows = problem::Rows {
        a: rows.a.clone(),
        lower: rows.lower.clone(),
        upper: rows.upper.clone(),
        origins: (0..rows.a.ncols()).map(Origin::Group).collect(),
    };
    constraints
}

/// The least and the most total weight the assets with `member` 1 can hold in a portfolio
/// summing to 1 within resolved `lower` and `upper` bounds: their own bounds' sums, or what the
/// other assets' bounds leave of the budget, whichever is tighter.
fn group_range(member: &[f64], lower: &DVector<f64>, upper: &DVector<f64>) -> (f64, f64) {
    let sum = |bounds: &DVector<f64>, inside: bool| -> f64 {
        bounds
            .iter()
            .zip(member)
            .filter(|&(_, &m)| (m != 0.0) == inside)
            .map(|(b, _)| b)
            .sum()
    };
    (
        sum(lower, true).max(1.0 - sum(upper, false)),
        sum(upper, true).min(1.0 - sum(lower, false)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::certificate::Solve;
    use crate::constraints::feasibility::{
        Ends, ReturnRange, feasible_start, interior_start, meets, reduced_costs,
    };
    use crate::kkt;
    use crate::measures::variance;
    use crate::methods::long_only_weights;
    use crate::solver::Steps;
    use crate::test_support::{
        SplitMix64, assert_weights_close, full_rank_prices, uncorrelated_returns,
    };
    use crate::{CovarianceConfig, MeanVariance, MinVariance, Returns, WeightBounds, Weights};
    use nalgebra::{DMatrix, dmatrix, dvector};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn test_a_range_narrower_than_rounding_snaps_to_the_nearer_end() {
        // Returns of 100, 100 + 5e-11 and 100: the whole range is within rounding, and a
        // target at its top is only reached by the second asset.
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let mean_variance = MeanVariance::target_return(100.0 + 5e-11)
            .expected_returns(dvector![100.0, 100.0 + 5e-11, 100.0].as_slice());
        assert_weights_close(
            &allocator.allocate(&mean_variance).unwrap(),
            &Weights::from(vec![0.0, 1.0, 0.0]),
            1e-15,
        );
    }

    #[test]
    fn test_bounded_min_variance_water_fills() {
        let allocator = Returns::returns_matrix(uncorrelated_returns()).unwrap();
        let config = CovarianceConfig::default();
        assert_weights_close(
            &allocator
                .allocate(&MinVariance::default().covariance(config.clone()))
                .unwrap(),
            &Weights::from(vec![4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0]),
            1e-12,
        );

        // A cap of 50% on the first asset passes the rest to the others in proportion to
        // inverse variance, 1/3 and 1/6.
        let capped = WeightBounds::per_asset(vec![0.0; 3], vec![0.5, 1.0, 1.0]);
        let weights = allocator
            .allocate(
                &MinVariance::default()
                    .covariance(config.clone())
                    .bounds(capped),
            )
            .unwrap();
        assert_weights_close(
            &weights,
            &Weights::from(vec![0.5, 1.0 / 3.0, 1.0 / 6.0]),
            1e-12,
        );

        // A floor of 25% on the last asset leaves 75% to split 2 : 1.
        let floored = WeightBounds::per_asset(vec![0.0, 0.0, 0.25], vec![0.5, 1.0, 1.0]);
        let weights = allocator
            .allocate(
                &MinVariance::default()
                    .covariance(config.clone())
                    .bounds(floored),
            )
            .unwrap();
        assert_weights_close(&weights, &Weights::from(vec![0.5, 0.25, 0.25]), 1e-12);

        // Floors and caps of 1/3 leave equal weights as the only portfolio.
        let pinned = WeightBounds::uniform(1.0 / 3.0, 1.0 / 3.0);
        let weights = allocator
            .allocate(&MinVariance::default().covariance(config).bounds(pinned))
            .unwrap();
        assert_weights_close(&weights, &Weights::from(vec![1.0 / 3.0; 3]), 1e-15);
    }

    #[test]
    fn test_bounds_that_dont_bind_change_nothing() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let config = CovarianceConfig::default().shrinkage(0.2);
        let loose = WeightBounds::uniform(0.0, 1.0);
        assert_eq!(
            allocator
                .allocate(
                    &MinVariance::default()
                        .covariance(config.clone())
                        .bounds(loose.clone())
                )
                .unwrap(),
            allocator
                .allocate(&MinVariance::default().covariance(config))
                .unwrap()
        );
        for mean_variance in [
            MeanVariance::risk_aversion(5.0),
            MeanVariance::target_return(0.004),
        ] {
            let mean_variance =
                mean_variance.expected_returns(dvector![0.002, 0.006, 0.003].as_slice());
            assert_eq!(
                allocator
                    .allocate(&mean_variance.clone().bounds(loose.clone()))
                    .unwrap(),
                allocator.allocate(&mean_variance).unwrap()
            );
        }
    }

    #[test]
    fn test_bounded_mean_variance_targets_the_reachable_range() {
        let allocator = Returns::returns_matrix(uncorrelated_returns()).unwrap();
        let mu = dvector![0.003, 0.003, 0.001];
        let bounds = WeightBounds::uniform(0.0, 0.6);

        // The lowest return fills the last asset to 60% first, then the first to 40%.
        let mean_variance = MeanVariance::target_return(0.004).expected_returns(mu.as_slice());
        match allocator.allocate(&mean_variance.bounds(bounds.clone())) {
            Err(CutupError::TargetReturnOutOfRange {
                target_return,
                lowest,
                highest,
            }) => {
                assert_eq!(target_return, 0.004);
                assert!((lowest - 0.0018).abs() < 1e-15, "{lowest}");
                assert_eq!(highest, 0.003);
            }
            other => panic!("{other:?}"),
        }

        // At the highest return the last asset holds nothing, and the two tied assets split
        // the weight by minimum variance, 2/3 and 1/3, until the 60% cap binds.
        let mean_variance = MeanVariance::target_return(0.003).expected_returns(mu.as_slice());
        let weights = allocator
            .allocate(&mean_variance.bounds(bounds.clone()))
            .unwrap();
        assert_weights_close(&weights, &Weights::from(vec![0.6, 0.4, 0.0]), 1e-12);

        // In between, the target holds and the weights stay within the bounds.
        let mean_variance = MeanVariance::target_return(0.0025).expected_returns(mu.as_slice());
        let weights = allocator.allocate(&mean_variance.bounds(bounds)).unwrap();
        let achieved: f64 = weights.iter().zip(mu.iter()).map(|(w, m)| w * m).sum();
        assert!((achieved - 0.0025).abs() < 1e-15, "{achieved}");
        assert!(
            weights.iter().all(|&w| (0.0..=0.6).contains(&w)),
            "{weights:?}"
        );
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-15);
    }

    fn three() -> Vec<String> {
        ["A", "B", "C"].map(String::from).to_vec()
    }

    #[test]
    fn test_resolved_caps_leave_room_for_the_other_floors() {
        let resolved = WeightBounds::default().resolve(&three()).unwrap();
        assert_eq!(resolved.upper, dvector![1.0, 1.0, 1.0]);
        let resolved = WeightBounds::per_asset(vec![0.2, 0.1, 0.0], vec![f64::INFINITY; 3])
            .resolve(&three())
            .unwrap();
        assert_weights_close(
            &Weights::from(resolved.upper.as_slice().to_vec()),
            &Weights::from(vec![0.9, 0.8, 0.7]),
            1e-15,
        );
    }

    #[test]
    fn test_bounds_exactly_at_the_rounding_allowance_are_feasible() {
        // Floors summing to exactly 1 + 1e-12 are rounding, and are rescaled to sum to 1.
        let resolved = WeightBounds::per_asset(vec![1.0 + 1e-12, 0.0, 0.0], vec![2.0; 3])
            .resolve(&three())
            .unwrap();
        assert!((resolved.lower.sum() - 1.0).abs() <= f64::EPSILON);
        // Caps summing to exactly 1 − 1e-12 are rounding too.
        assert!(
            WeightBounds::per_asset(vec![0.0; 3], vec![1.0 - 1e-12, 0.0, 0.0])
                .resolve(&three())
                .is_ok()
        );
    }

    #[test]
    fn test_invalid_per_asset_bounds_are_rejected() {
        let invalid = |field, column, value| CutupError::InvalidAssetValue {
            field,
            column,
            asset: three()[column].clone(),
            value,
        };
        let resolve = |lower: Vec<f64>, upper: Vec<f64>| {
            WeightBounds::per_asset(lower, upper).resolve(&three())
        };
        assert_eq!(
            resolve(vec![0.0, -0.1, 0.0], vec![1.0; 3]).unwrap_err(),
            invalid("lower_bound", 1, -0.1)
        );
        assert_eq!(
            resolve(vec![0.0, 0.0, f64::INFINITY], vec![f64::INFINITY; 3]).unwrap_err(),
            invalid("lower_bound", 2, f64::INFINITY)
        );
        assert_eq!(
            resolve(vec![0.0, 0.3, 0.0], vec![1.0, 0.2, 1.0]).unwrap_err(),
            invalid("upper_bound", 1, 0.2)
        );
    }

    #[test]
    fn test_interior_start_spreads_the_room_above_the_floors() {
        let bounds = active_set::Bounds::new(dvector![0.1, 0.0, 0.0], dvector![0.5, 1.0, 1.0]);
        // Room 2.4 for the 0.9 left above the floors: 0.375 of each asset's room.
        assert_weights_close(
            &Weights::from(interior_start(&bounds).as_slice().to_vec()),
            &Weights::from(vec![0.25, 0.375, 0.375]),
            1e-15,
        );
        // With no room, the floors.
        let fixed = active_set::Bounds::new(dvector![0.5, 0.5], dvector![0.5, 0.5]);
        assert_eq!(interior_start(&fixed), dvector![0.5, 0.5]);
    }

    #[test]
    fn test_reachable_snaps_targets_within_rounding_of_an_end() {
        let unit = active_set::Bounds::new(dvector![0.0, 0.0], dvector![1.0, 1.0]);
        // From 0 to 1. The top's portfolio earns 1, and the next asset 0, so its rounding is
        // 1e-12: a target exactly that far inside snaps to it. The bottom's earns exactly 0,
        // but a target just above it moves weight into the asset earning 1, so it's 1e-12 too.
        let range = ReturnRange::new(&dvector![0.0, 1.0], &unit, &mut Steps::default()).unwrap();
        assert_eq!(range.reachable(1.0 - 1e-12), Ok(1.0));
        assert_eq!(range.reachable(1.0 - 2e-12), Ok(1.0 - 2e-12));
        assert_eq!(range.reachable(1.0 + 1e-12), Ok(1.0));
        assert!(range.reachable(1.0 + 2e-12).is_err());
        assert_eq!(range.reachable(1e-12), Ok(0.0));
        assert_eq!(range.reachable(2e-12), Ok(2e-12));
        assert_eq!(range.reachable(-1e-12), Ok(0.0));
        assert!(range.reachable(-2e-12).is_err());
        // With no asset left to move into, as when the bounds hold every asset at its cap,
        // only the end's own terms count.
        let full = active_set::Bounds::new(dvector![0.0, 0.0], dvector![0.5, 0.5]);
        let range = ReturnRange::new(&dvector![1.0, 3.0], &full, &mut Steps::default()).unwrap();
        assert_eq!(range.tolerances, (2e-12, 2e-12));
        // In a range within rounding, a target goes to the nearer end, and halfway to the top.
        let narrow = ReturnRange::new(
            &dvector![1.0, 1.0 + 4.0 * f64::EPSILON],
            &unit,
            &mut Steps::default(),
        )
        .unwrap();
        assert_eq!(narrow.reachable(1.0 + f64::EPSILON), Ok(1.0));
        assert_eq!(
            narrow.reachable(1.0 + 3.0 * f64::EPSILON),
            Ok(1.0 + 4.0 * f64::EPSILON)
        );
        assert_eq!(
            narrow.reachable(1.0 + 2.0 * f64::EPSILON),
            Ok(1.0 + 4.0 * f64::EPSILON)
        );
    }

    #[test]
    fn test_each_end_rounds_by_its_own_portfolio() {
        let unit = active_set::Bounds::new(dvector![0.0, 0.0, 0.0], dvector![1.0, 1.0, 1.0]);
        // The top holds only the second asset, so the first's −1e6 doesn't widen its rounding,
        // 2e-14. The bottom holds the first, so its rounding is 1e-6.
        let mu = dvector![-1e6, 0.02, 0.02 - 5e-7];
        let range = ReturnRange::new(&mu, &unit, &mut Steps::default()).unwrap();
        assert_eq!(range.reachable(0.02 - 1e-7), Ok(0.02 - 1e-7));
        assert_eq!(range.reachable(0.02 - 1e-14), Ok(0.02));
        assert_eq!(range.reachable(-1e6 + 5e-7), Ok(-1e6));
        assert_eq!(range.reachable(-1e6 + 2e-6), Ok(-1e6 + 2e-6));
        assert!(range.reachable(0.02 + 1e-13).is_err());
        assert!(range.reachable(-1e6 - 2e-6).is_err());
    }

    /// The start [`ReturnRange::target_problem`] gives for `target`, checked to be within the
    /// bounds, sum to 1 and reach the target.
    fn start(mu: &DVector<f64>, bounds: &active_set::Bounds, target: f64) -> DVector<f64> {
        let problem =
            ReturnRange::target_problem(mu, bounds.clone(), target, &mut Steps::default()).unwrap();
        let w = problem.start;
        assert!((w.sum() - 1.0).abs() <= 1e-15, "{w:?}");
        assert!((0..w.len()).all(|i| bounds.lower[i] <= w[i] && w[i] <= bounds.upper[i]));
        let scale = mu.amax();
        assert!(
            (mu.dot(&w) - target).abs() <= 1e-15 * scale,
            "{} vs {target}",
            mu.dot(&w)
        );
        w
    }

    #[test]
    fn test_expected_returns_of_minus_and_plus_zero_are_a_tie() {
        // -0 and +0 are the same expected return, so they fill in column order, as any tie
        // does. `total_cmp` alone puts -0 first, and a target between them and the highest
        // would start in the second asset rather than the first.
        let unit = active_set::Bounds::new(dvector![0.0, 0.0, 0.0], dvector![1.0, 1.0, 1.0]);
        for signs in [[-0.0, 0.0], [0.0, -0.0], [-0.0, -0.0]] {
            let signed = dvector![signs[0], signs[1], 0.01];
            assert_eq!(
                start(&signed, &unit, 0.005),
                start(&dvector![0.0, 0.0, 0.01], &unit, 0.005),
                "{signs:?}"
            );
        }
    }

    #[test]
    fn test_the_start_holds_only_assets_near_the_target() {
        let unit =
            active_set::Bounds::new(dvector![0.0, 0.0, 0.0, 0.0], dvector![1.0, 1.0, 1.0, 1.0]);
        let mu = dvector![-1e6, 0.02, 0.0199995, 0.01];
        // Near the top, only the second and third assets; lower, the third and fourth; far
        // lower, the fourth and first. The first is held only where the target needs it.
        let w = start(&mu, &unit, 0.02 - 1e-7);
        assert_eq!((w[0], w[3]), (0.0, 0.0));
        let w = start(&mu, &unit, 0.0199995 - 1e-4);
        assert_eq!((w[0], w[1]), (0.0, 0.0));
        let w = start(&mu, &unit, -5e5);
        assert_eq!((w[1], w[2]), (0.0, 0.0));
        assert!((w[0] - 0.5).abs() < 1e-6);
        // With floors and caps, and still reaching the target.
        let bounds =
            active_set::Bounds::new(dvector![0.0, 0.1, 0.0, 0.2], dvector![0.5, 0.6, 0.15, 1.0]);
        assert_eq!(start(&mu, &bounds, 0.016)[0], 0.0);
        start(&mu, &bounds, -1e5);
        // Means near f64::MAX don't overflow it.
        let huge = dvector![-f64::MAX, f64::MAX / 2.0, f64::MAX];
        let w = start(
            &huge,
            &active_set::Bounds::new(dvector![0.0, 0.0, 0.0], dvector![1.0, 1.0, 1.0]),
            f64::MAX * 0.75,
        );
        assert_eq!(w[0], 0.0);
    }

    #[test]
    fn test_the_start_slides_the_budget_along_the_returns() {
        let cap = active_set::Bounds::new(DVector::zeros(4), DVector::from_element(4, 0.5));
        let start = |mu: &DVector<f64>, bounds: &active_set::Bounds, target: f64| {
            start(mu, bounds, target)
                .iter()
                .map(|w| (w * 1e12).round() / 1e12)
                .collect::<Vec<_>>()
        };
        // From 1500 to 3500: the window of 1 slides from [0, 0, 0.5, 0.5] to [0.5, 0.5, 0, 0],
        // through [0, 0.5, 0.5, 0] at 2500.
        let mu = dvector![1000.0, 2000.0, 3000.0, 4000.0];
        assert_eq!(start(&mu, &cap, 3400.0), [0.0, 0.05, 0.5, 0.45]);
        assert_eq!(start(&mu, &cap, 2500.0), [0.0, 0.5, 0.5, 0.0]);
        assert_eq!(start(&mu, &cap, 1600.0), [0.45, 0.5, 0.05, 0.0]);
        // Tied expected returns are laid in column order.
        let tied = dvector![0.0, 1.0, 1.0, 2.0];
        let unit = active_set::Bounds::new(DVector::zeros(4), DVector::from_element(4, 1.0));
        assert_eq!(start(&tied, &unit, 1.2), [0.0, 0.8, 0.0, 0.2]);
        assert_eq!(start(&tied, &unit, 0.5), [0.5, 0.0, 0.5, 0.0]);
        assert_eq!(start(&tied, &cap, 1.2), [0.0, 0.5, 0.3, 0.2]);
        // Uncapped, each asset's stretch is the budget left after the floors, here 0.6.
        let floors = active_set::Bounds::new(
            dvector![0.1, 0.1, 0.1, 0.1],
            DVector::from_element(4, f64::INFINITY),
        );
        assert_eq!(start(&mu, &floors, 2500.0), [0.1, 0.4, 0.4, 0.1]);
    }

    #[test]
    fn test_a_target_across_several_bounded_assets_is_reached() {
        // Close to a case from the property tests, where a start that moved weight between the
        // closest pair one bound at a time fell short of the target, and the solve failed.
        let returns = DMatrix::from_vec(
            14,
            4,
            vec![
                0.0,
                0.043021496,
                0.0,
                0.039817187,
                0.0,
                0.0,
                0.0,
                0.0,
                -0.031959524,
                0.0,
                -0.003818411,
                -0.020443345,
                -0.017913865,
                -0.034875112,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.037736578,
                0.043941819,
                0.0,
                0.0,
                0.0,
                0.0,
                -0.021989019,
                -0.028166691,
                0.0,
                -0.030074956,
                -0.005915370,
                -0.008912545,
                -0.014654237,
                0.0,
                0.0,
                0.041957695,
                0.047556898,
                -0.018680320,
                0.0,
                0.025386184,
                0.020801107,
                -0.038463244,
                -0.049684629,
                0.006717366,
                0.036041461,
                -0.033560917,
                -0.017856673,
                -0.048719500,
                0.043808973,
                0.019405156,
                0.045918587,
                -0.045944856,
                0.027652960,
                0.009290532,
            ],
        );
        let mu = returns.row_mean().transpose();
        let data = Returns::returns_matrix(returns).unwrap();
        let bounds = WeightBounds::per_asset(
            vec![0.0, 0.068065541, 0.0, 0.185450640],
            vec![0.688408852, f64::INFINITY, 0.730141329, 0.276657586],
        );
        let target = 0.0011;
        let weights = data
            .allocate(&MeanVariance::target_return(target).bounds(bounds))
            .unwrap();
        let earned = mu.dot(&DVector::from_column_slice(weights.as_slice()));
        assert!((earned - target).abs() <= 1e-12 * mu.amax(), "{earned}");
    }

    #[test]
    fn test_a_target_just_off_an_end_earning_nothing_snaps_to_it() {
        // The lowest return portfolio earns exactly 0, but a target 1.79e-13 above it needs
        // about 3e-16 of the asset earning 616.5, below the rounding of the other weights.
        let bounds = WeightBounds::per_asset(vec![0.0, 0.2, 0.2], vec![1.0, 1.0, 1.0]);
        let mu = [616.5, 0.0, 0.0];
        for seed in [3, 5, 7] {
            let data =
                Returns::returns_matrix(crate::test_support::factor_returns(3, 30, seed)).unwrap();
            let method = MeanVariance::target_return(1.79e-13)
                .expected_returns(mu)
                .bounds(bounds.clone());
            let weights = data.allocate(&method).unwrap();
            assert_eq!(weights[0], 0.0);
        }
    }

    #[test]
    fn test_targets_near_the_top_beside_a_far_mean_are_reached() {
        // The first asset is a hundred times as volatile, so the minimum variance portfolio
        // holds none of it either.
        let mut returns = crate::test_support::factor_returns(3, 40, 7);
        returns.column_mut(0).scale_mut(100.0);
        let data = Returns::returns_matrix(returns).unwrap();
        let mu = [-1e6, 0.02, 0.02 - 5e-7];
        // Between the two highest means, which the first asset isn't needed to reach.
        for target in [0.02 - 4e-7, 0.02 - 1e-7, 0.02 - 1e-9, 0.02 - 1e-11] {
            let method = MeanVariance::target_return(target).expected_returns(mu);
            let weights = data.allocate(&method).unwrap();
            let earned: f64 = weights.iter().zip(mu).map(|(w, m)| w * m).sum();
            assert!(
                (earned - target).abs() <= 1e-12 * target,
                "{earned} vs {target}"
            );
        }
        // So the frontier stays evenly spaced on them.
        let frontier = data
            .frontier(&MeanVariance::risk_aversion(1.0).expected_returns(mu), 5)
            .unwrap();
        assert_eq!(frontier.len(), 5);
        let (lowest, highest) = (frontier[0].expected_return(), frontier[4].expected_return());
        for (k, point) in frontier.iter().enumerate() {
            let want = lowest + (highest - lowest) * k as f64 / 4.0;
            assert!(
                (point.expected_return() - want).abs() <= 1e-12 * want.abs(),
                "{k}: {}",
                point.expected_return()
            );
        }
    }

    #[test]
    fn test_a_target_at_an_end_needs_only_the_budget() {
        let unit = active_set::Bounds::new(dvector![0.0, 0.0, 0.0], dvector![1.0, 1.0, 1.0]);
        let mu = dvector![0.1, 0.2, 0.3];
        let budget = vec![Origin::Budget];
        let both = vec![Origin::Budget, Origin::TargetReturn];
        for (target, origins) in [(0.1, &budget), (0.3, &budget), (0.2, &both)] {
            let problem =
                ReturnRange::target_problem(&mu, unit.clone(), target, &mut Steps::default())
                    .unwrap();
            assert_eq!(&problem.equalities.origins, origins, "{target}");
            assert_eq!(problem.equalities.e.ncols(), origins.len(), "{target}");
        }
    }

    #[test]
    fn test_groups_resolve_to_rows_narrowed_to_what_their_members_can_hold() {
        // Caps of 0.6 leave A and C at least 0.4 together, and B and A too, so floors up to
        // that are met already and dropped, as is a cap at or above the 1 they can hold. An
        // asset listed twice counts once.
        let resolved = WeightBounds::uniform(0.0, 0.6)
            .group(["A", "C"], 0.4, f64::INFINITY)
            .group(["B", "A", "B"], 0.1, 0.5)
            .group(["A", "C"], 0.4 + 1e-9, 1.0 - 1e-9)
            .resolve(&three())
            .unwrap();
        let rows = &resolved.rows;
        assert_eq!(
            rows.a,
            DMatrix::from_row_slice(3, 3, &[1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
        );
        assert_eq!(
            rows.lower,
            dvector![f64::NEG_INFINITY, f64::NEG_INFINITY, 0.4 + 1e-9]
        );
        assert_eq!(rows.upper, dvector![f64::INFINITY, 0.5, 1.0 - 1e-9]);
        // By column, with a floor on the others that leaves at most 0.7, and equal limits.
        let resolved = WeightBounds::per_asset(vec![0.0, 0.0, 0.3], vec![1.0; 3])
            .group([0, 1], 0.2, 0.7)
            .group([1], 0.3, 0.3)
            .resolve(&three())
            .unwrap();
        assert_eq!(resolved.rows.lower, dvector![0.2, 0.3]);
        assert_eq!(resolved.rows.upper, dvector![f64::INFINITY, 0.3]);
        // Without groups, none.
        assert_eq!(
            WeightBounds::default()
                .resolve(&three())
                .unwrap()
                .rows
                .a
                .ncols(),
            0
        );
    }

    #[test]
    fn test_the_range_of_a_group_is_its_members_or_what_the_others_leave() {
        let (lower, upper) = (dvector![0.1, 0.2, 0.0], dvector![0.3, 0.9, 0.5]);
        // A and C: 0.1 to 0.8 alone, but B takes 0.2 to 0.9 of the budget.
        assert_eq!(group_range(&[1.0, 0.0, 1.0], &lower, &upper), (0.1, 0.8));
        assert_eq!(group_range(&[0.0, 1.0, 0.0], &lower, &upper), (0.2, 0.9));
        let (lower, upper) = (dvector![0.0, 0.0, 0.0], dvector![0.3, 0.3, 0.3]);
        assert_eq!(group_range(&[1.0, 1.0, 0.0], &lower, &upper), (0.7, 0.6));
    }

    #[test]
    fn test_invalid_groups_are_rejected() {
        let resolve = |bounds: WeightBounds| bounds.resolve(&three());
        let invalid = |field, value| Err(CutupError::InvalidConfig { field, value });
        let bounds = WeightBounds::default;
        assert_eq!(
            resolve(bounds().group(Vec::<usize>::new(), 0.0, 1.0)),
            invalid("group", 0.0)
        );
        assert_eq!(
            resolve(bounds().group(["A"], -0.1, 1.0)),
            invalid("group_lower_bound", -0.1)
        );
        assert_eq!(
            resolve(bounds().group(["A"], f64::INFINITY, f64::INFINITY)),
            invalid("group_lower_bound", f64::INFINITY)
        );
        assert!(matches!(
            resolve(bounds().group(["A"], f64::NAN, 1.0)),
            Err(CutupError::InvalidConfig {
                field: "group_lower_bound",
                ..
            })
        ));
        assert_eq!(
            resolve(bounds().group(["A"], 0.5, 0.4)),
            invalid("group_upper_bound", 0.4)
        );
        assert!(matches!(
            resolve(bounds().group(["A"], 0.0, f64::NAN)),
            Err(CutupError::InvalidConfig {
                field: "group_upper_bound",
                ..
            })
        ));
        assert!(matches!(
            resolve(bounds().group(["A", "D"], 0.0, 1.0)),
            Err(CutupError::UnknownAsset { .. })
        ));
    }

    #[test]
    fn test_a_group_its_members_cant_meet_is_named() {
        let named = |group: &str| {
            Err(CutupError::InfeasibleGroups {
                group: Some(group.into()),
            })
        };
        let capped = || WeightBounds::uniform(0.0, 0.4);
        // A and B hold at most 0.8 under caps of 0.4, and at least 0.6 with C's cap.
        assert_eq!(
            capped().group(["B", "A"], 0.9, 1.0).resolve(&three()),
            named("A + B")
        );
        assert_eq!(
            capped().group([0, 1], 0.0, 0.1).resolve(&three()),
            named("A + B")
        );
        // Within 1e-12 is rounding, and the limit is moved onto what the members can hold.
        let resolved = capped()
            .group(["A", "B"], 0.8 + 1e-12, 1.0)
            .resolve(&three())
            .unwrap();
        assert_eq!(resolved.rows.lower, dvector![0.8]);
        assert!(
            capped()
                .group(["A", "B"], 0.8 + 2e-12, 1.0)
                .resolve(&three())
                .is_err()
        );
        let resolved = capped()
            .group(["A", "B"], 0.0, 0.6 - 1e-12)
            .resolve(&three())
            .unwrap();
        assert_eq!(resolved.rows.upper, dvector![0.6]);
        assert!(
            capped()
                .group(["A", "B"], 0.0, 0.6 - 2e-12)
                .resolve(&three())
                .is_err()
        );
    }

    /// Checks `w` sums to 1 and meets resolved `bounds`, groups included, to `tolerance`.
    fn assert_feasible(w: &DVector<f64>, bounds: &active_set::Bounds, tolerance: f64) {
        assert!((w.sum() - 1.0).abs() <= tolerance, "{w:?}");
        for i in 0..w.len() {
            assert!(bounds.lower[i] - tolerance <= w[i] && w[i] <= bounds.upper[i] + tolerance);
        }
        let totals = bounds.rows.a.tr_mul(w);
        for j in 0..totals.len() {
            assert!(
                bounds.rows.lower[j] - tolerance <= totals[j]
                    && totals[j] <= bounds.rows.upper[j] + tolerance,
                "group {j}: {}",
                totals[j]
            );
        }
    }

    #[test]
    fn test_the_start_meets_the_groups_or_finds_they_cant_all_be_met() {
        // Equal weights, the start without groups, break both groups.
        let bounds = WeightBounds::uniform(0.0, 0.6)
            .group(["A", "B"], 0.0, 0.5)
            .group(["B", "C"], 0.0, 0.5)
            .resolve(&three())
            .unwrap();
        let mut steps = Steps::default();
        assert_feasible(
            &feasible_start(&bounds, &mut steps).unwrap(),
            &bounds,
            1e-15,
        );
        // It's a vertex the simplex method pivots to, and those pivots count.
        assert!(steps.simplex > 0, "{steps:?}");
        assert_eq!((steps.active_set, steps.newton), (0, 0));
        // Without groups, the start strictly inside the bounds, found with no pivots at all.
        let plain = WeightBounds::uniform(0.0, 0.6).resolve(&three()).unwrap();
        let mut steps = Steps::default();
        assert_eq!(
            feasible_start(&plain, &mut steps).unwrap(),
            interior_start(&plain)
        );
        assert_eq!(steps, Steps::default());
        // Each pair at least 0.7 needs 1.05 in all.
        let pairs = WeightBounds::default()
            .group(["A", "B"], 0.7, 1.0)
            .group(["B", "C"], 0.7, 1.0)
            .group(["A", "C"], 0.7, 1.0)
            .resolve(&three())
            .unwrap();
        assert_eq!(
            feasible_start(&pairs, &mut Steps::default()),
            Err(CutupError::InfeasibleGroups { group: None })
        );
        // Caps that leave the budget 1e-10 short, which the simplex method's tolerance takes
        // as met, can't all be met.
        let short = WeightBounds::default()
            .group(["A"], 0.0, 0.3)
            .group(["B"], 0.0, 0.3)
            .group(["C"], 0.0, 0.4 - 1e-10)
            .resolve(&three())
            .unwrap();
        assert_eq!(
            feasible_start(&short, &mut Steps::default()),
            Err(CutupError::InfeasibleGroups { group: None })
        );
    }

    #[test]
    fn test_a_start_meets_the_bounds_and_groups_to_within_rounding() {
        // Rounding of 0.25, so every value is exact: bounds of 0 to 0.5, and the first two
        // from 0.25 to 0.75 together.
        let bounds = active_set::Bounds {
            lower: DVector::zeros(3),
            upper: DVector::from_element(3, 0.5),
            rows: active_set::Rows {
                a: DMatrix::from_column_slice(3, 1, &[1.0, 1.0, 0.0]),
                lower: dvector![0.25],
                upper: dvector![0.75],
            },
        };
        let meets = |w: [f64; 3]| meets(&bounds, &DVector::from_row_slice(&w), 0.25);
        assert!(meets([0.25, 0.25, 0.5]));
        // At each limit's rounding, and past it.
        assert!(meets([-0.25, 0.75, 0.5]));
        assert!(!meets([-0.375, 0.875, 0.5]));
        assert!(meets([0.5, 0.5, 0.25]));
        assert!(!meets([0.625, 0.5, 0.25]));
        // Only the group missed.
        assert!(!meets([0.75, 0.375, -0.125]));
        assert!(meets([0.0, 0.0, 0.75]));
        assert!(!meets([0.0, -0.125, 0.75]));
        assert!(meets([0.25, 0.25, 0.75]));
        assert!(!meets([0.25, 0.25, 0.875]));
        assert!(meets([0.25, 0.25, 0.25]));
        assert!(!meets([0.25, 0.25, 0.125]));
    }

    #[test]
    fn test_a_group_without_a_name_goes_by_its_members_numbered_where_thats_taken() {
        let bounds = WeightBounds::default()
            // In column order, whatever order they were given in.
            .group(["B", "A"], 0.0, 0.5)
            .named_group("paid", ["A", "C"], 0.0, 0.9)
            // The same members again, and again by column, each once.
            .group(["A", "B"], 0.0, 0.6)
            .group([1, 0, 1], 0.0, 0.7)
            // A name that was given is kept, though it's the next a derived one would take:
            // the next group steps past it.
            .named_group("A + B (4)", ["C"], 0.0, 1.0)
            .group(["A", "B"], 0.0, 0.8)
            .group(["C"], 0.0, 1.0);
        let names = bounds.names(&three()).unwrap();
        assert_eq!(
            names.groups,
            [
                "A + B",
                "paid",
                "A + B (2)",
                "A + B (3)",
                "A + B (4)",
                "A + B (5)",
                "C"
            ]
        );
        // A name given to a later group is taken from the start.
        let bounds = WeightBounds::default()
            .group(["A", "B"], 0.0, 0.5)
            .named_group("A + B", ["C"], 0.0, 1.0);
        assert_eq!(
            bounds.names(&three()).unwrap().groups,
            ["A + B (2)", "A + B"]
        );
        // A member that isn't an asset is the error it is when the bounds are resolved.
        let unknown = WeightBounds::default().group(["A", "D"], 0.0, 0.5);
        assert_eq!(
            unknown.names(&three()),
            Err(unknown.resolve(&three()).unwrap_err())
        );
    }

    #[test]
    fn test_an_assets_cap_is_the_one_the_bounds_give_it() {
        // None by default, though resolving leaves each asset what the other floors do: all
        // of the budget.
        let names = WeightBounds::default().names(&three()).unwrap();
        assert_eq!(
            names.caps,
            dvector![f64::INFINITY, f64::INFINITY, f64::INFINITY]
        );
        assert!(names.groups.is_empty());
        // A uniform cap, with one asset's own in its place.
        let bounds = WeightBounds::uniform(0.0, 0.4).asset("C", 0.1, 0.6);
        assert_eq!(
            bounds.names(&three()).unwrap().caps,
            dvector![0.4, 0.4, 0.6]
        );
        // A cap for each asset, as given: 0.9 for B, which resolving lowers to the 0.8 that
        // the other floors leave.
        let bounds = WeightBounds::per_asset(vec![0.1, 0.0, 0.1], vec![0.5, 0.9, 0.7]);
        assert_eq!(
            bounds.names(&three()).unwrap().caps,
            dvector![0.5, 0.9, 0.7]
        );
        assert_eq!(bounds.resolve(&three()).unwrap().upper[1], 0.8);
        // A cap that isn't one says so as it does when the bounds are resolved.
        let wrong = WeightBounds::per_asset(vec![0.0; 3], vec![0.5; 2]);
        assert_eq!(
            wrong.names(&three()),
            Err(wrong.resolve(&three()).unwrap_err())
        );
    }

    #[test]
    fn test_a_name_changes_only_what_a_group_is_called() {
        let grouped = |name: Option<&str>| {
            let bounds = WeightBounds::uniform(0.0, 0.6);
            match name {
                Some(name) => bounds.named_group(name, ["A", "B"], 0.1, 0.5),
                None => bounds.group(["A", "B"], 0.1, 0.5),
            }
        };
        // The same rows, whatever it's called, a name that reads like its members included.
        let unnamed = grouped(None).resolve(&three()).unwrap();
        assert_eq!(unnamed.rows.upper, dvector![0.5]);
        for name in ["paid", "A + B", " "] {
            assert_eq!(grouped(Some(name)).resolve(&three()).unwrap(), unnamed);
        }
        // Named or not, the bounds differ: a name is part of them.
        assert_ne!(grouped(Some("paid")), grouped(None));
        assert_ne!(grouped(Some("paid")), grouped(Some("free")));
    }

    #[test]
    fn test_a_groups_name_is_given_once_and_isnt_empty() {
        let duplicate = |name: &str| Err(CutupError::DuplicateConstraint { name: name.into() });
        let bounds = WeightBounds::default;
        assert_eq!(
            bounds().named_group("", ["A"], 0.0, 1.0).resolve(&three()),
            Err(CutupError::InvalidConfig {
                field: "group_name",
                value: 0.0
            })
        );
        // The first name that's given again, in the order the groups were added.
        let repeated = bounds()
            .named_group("x", ["A"], 0.0, 1.0)
            .named_group("y", ["B"], 0.0, 1.0)
            .named_group("y", ["C"], 0.0, 1.0)
            .named_group("x", ["B"], 0.0, 1.0);
        assert_eq!(repeated.resolve(&three()), duplicate("y"));
        // The same members under two names are two groups, as they are under none, and a name
        // may match what an unnamed group's members read as: only given names are compared.
        let overlapping = bounds()
            .named_group("x", ["A", "B"], 0.0, 0.9)
            .named_group("y", ["A", "B"], 0.1, 1.0)
            .group(["A", "B"], 0.0, 0.8)
            .group(["A", "B"], 0.2, 1.0)
            .named_group("A + B", ["A", "B"], 0.0, 0.7);
        let resolved = overlapping.resolve(&three()).unwrap();
        assert_eq!(resolved.rows.a.ncols(), 5);
        // A name that differs only in case, or by a space, is another name.
        let near = bounds()
            .named_group("paid", ["A"], 0.0, 1.0)
            .named_group("Paid", ["B"], 0.0, 1.0)
            .named_group("paid ", ["C"], 0.0, 1.0);
        assert!(near.resolve(&three()).is_ok());
    }

    #[test]
    fn test_a_named_group_its_members_cant_meet_goes_by_its_name() {
        let infeasible = |group: &str| {
            Err(CutupError::InfeasibleGroups {
                group: Some(group.into()),
            })
        };
        let capped = || WeightBounds::uniform(0.0, 0.4);
        // A and B hold at most 0.8 under caps of 0.4.
        assert_eq!(
            capped()
                .named_group("paid", ["B", "A"], 0.9, 1.0)
                .resolve(&three()),
            infeasible("paid")
        );
        // An unnamed group beside it still goes by its members, in column order, and a second
        // with the same members reads the same, as before groups took names.
        let unnamed = capped()
            .named_group("paid", ["A", "B"], 0.0, 1.0)
            .group(["A", "B"], 0.0, 1.0)
            .group(["B", "A"], 0.9, 1.0);
        assert_eq!(unnamed.resolve(&three()), infeasible("A + B"));
    }

    #[test]
    fn test_a_mistake_in_a_groups_name_isnt_hidden_by_one_that_cant_be_met() {
        let bounds = WeightBounds::uniform(0.0, 0.4)
            .named_group("x", ["A", "B"], 0.9, 1.0)
            .named_group("x", ["C"], 0.0, 1.0);
        assert_eq!(
            bounds.resolve(&three()),
            Err(CutupError::DuplicateConstraint { name: "x".into() })
        );
        let bounds = WeightBounds::uniform(0.0, 0.4)
            .group(["A", "B"], 0.9, 1.0)
            .named_group("", ["C"], 0.0, 1.0);
        assert!(matches!(
            bounds.resolve(&three()),
            Err(CutupError::InvalidConfig {
                field: "group_name",
                ..
            })
        ));
    }

    #[test]
    fn test_a_mistake_in_a_group_isnt_hidden_by_one_that_cant_be_met() {
        let bounds = WeightBounds::uniform(0.0, 0.4)
            .group(["A", "B"], 0.9, 1.0)
            .group(["A", "D"], 0.0, 1.0);
        assert!(matches!(
            bounds.resolve(&three()),
            Err(CutupError::UnknownAsset { .. })
        ));
    }

    #[test]
    fn test_grouped_min_variance_water_fills_within_the_groups() {
        let allocator = Returns::returns_matrix(uncorrelated_returns()).unwrap();
        let solve = |bounds: WeightBounds| {
            let method = MinVariance::default()
                .covariance(CovarianceConfig::default())
                .bounds(bounds);
            allocator.allocate(&method).unwrap()
        };
        // Unbounded, 4/7, 2/7 and 1/7 by inverse variance. Capping the first two at 50%
        // together splits that 2 : 1 between them, and leaves the rest to the third.
        assert_weights_close(
            &solve(WeightBounds::default().group([0, 1], 0.0, 0.5)),
            &Weights::from(vec![1.0 / 3.0, 1.0 / 6.0, 0.5]),
            1e-12,
        );
        // A floor of 60% on the last two leaves 40% to the first, and splits the rest 2 : 1.
        assert_weights_close(
            &solve(WeightBounds::default().group([1, 2], 0.6, 1.0)),
            &Weights::from(vec![0.4, 0.4, 0.2]),
            1e-12,
        );
        // Groups that don't bind change nothing.
        assert_weights_close(
            &solve(WeightBounds::default().group([0, 2], 0.0, 0.9)),
            &Weights::from(vec![4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0]),
            1e-12,
        );
        // Each pair at least 0.7 can't hold at once.
        let pairs = WeightBounds::default()
            .group([0, 1], 0.7, 1.0)
            .group([1, 2], 0.7, 1.0)
            .group([0, 2], 0.7, 1.0);
        assert_eq!(
            allocator.allocate(&MinVariance::default().bounds(pairs)),
            Err(CutupError::InfeasibleGroups { group: None })
        );
    }

    #[test]
    fn test_grouped_mean_variance_shares_the_groups_multiplier() {
        // Risk aversion 1 on uncorrelated assets, variances 4, 8 and 16 in units of 1/30000:
        // each free weight is (μᵢ − ν)/σᵢ², ν the budget's multiplier. Long-only, the third
        // asset holds nothing. With the first two capped at 50% together, they share ν + η,
        // so with equal means they split it 2 : 1, and the third takes the rest.
        let allocator = Returns::returns_matrix(uncorrelated_returns()).unwrap();
        let method = |bounds: WeightBounds| {
            MeanVariance::risk_aversion(1.0)
                .expected_returns([0.0002, 0.0002, 0.0001])
                .covariance(CovarianceConfig::default())
                .bounds(bounds)
        };
        let free = allocator
            .allocate(&method(WeightBounds::default()))
            .unwrap();
        assert_eq!(free[2], 0.0);
        assert_weights_close(
            &allocator
                .allocate(&method(WeightBounds::default().group([0, 1], 0.0, 0.5)))
                .unwrap(),
            &Weights::from(vec![1.0 / 3.0, 1.0 / 6.0, 0.5]),
            1e-12,
        );
    }

    #[test]
    fn test_a_group_of_assets_at_their_floors_changes_nothing() {
        // A cap that doesn't bind on the assets mean-variance holds nothing of. Narrowed onto
        // the 0 its members' floors already force, the group's floor let the solver hold its
        // total there as well as every member, and the step had no unique solution.
        let mut failures = Vec::new();
        for seed in 0..10_u64 {
            let mut rng = SplitMix64::new(seed);
            let mut uniform = || rng.uniform();
            let n = 6 + (uniform() * 10.0) as usize;
            let rows: Vec<Vec<f64>> = (0..3 * n)
                .map(|_| {
                    let f = uniform() - 0.5;
                    (0..n)
                        .map(|i| {
                            let scale = 1.0 + i as f64 / n as f64;
                            0.0003 * i as f64 + 0.01 * f * scale + 0.01 * (uniform() - 0.5)
                        })
                        .collect()
                })
                .collect();
            let data = Returns::new(&rows).unwrap();
            let cap = (1.5 + uniform()) / n as f64;
            let gamma = 1.0 + 9.0 * uniform();
            for rebalance in [false, true] {
                let method = |bounds: WeightBounds| {
                    let method = MeanVariance::risk_aversion(gamma).bounds(bounds);
                    match rebalance {
                        true => method
                            .current_weights(vec![1.0 / n as f64; n])
                            .turnover_penalty(1e-4),
                        false => method,
                    }
                };
                let plain = WeightBounds::uniform(0.0, cap);
                let w = data.allocate(&method(plain.clone())).unwrap();
                let zeros: Vec<usize> = (0..n).filter(|&i| w[i] == 0.0).collect();
                match data.allocate(&method(plain.group(zeros, 0.0, 0.3))) {
                    Ok(grouped) => assert_weights_close(&grouped, &w, 1e-9),
                    Err(error) => failures.push((seed, rebalance, error)),
                }
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
    }

    #[test]
    fn test_the_range_with_groups_comes_from_the_simplex_method() {
        // C at most 0.5: the top holds 0.5 of C and 0.5 of B, 2.5, and the bottom all of A, 1.
        let bounds = WeightBounds::default()
            .group(["C"], 0.0, 0.5)
            .resolve(&three())
            .unwrap();
        let mu = dvector![1.0, 2.0, 3.0];
        let range = ReturnRange::new(&mu, &bounds, &mut Steps::default()).unwrap();
        assert_eq!((range.lowest, range.highest), (1.0, 2.5));
        // 1e-12 of each end's Σ|μᵢwᵢ| and of the next asset a target inside moves into: A
        // from the top, and from the bottom B, whose reduced cost is the least.
        let (low, high) = range.tolerances;
        assert!(
            (low - 3e-12).abs() < 1e-24 && (high - 3.5e-12).abs() < 1e-24,
            "{low} {high}"
        );
        // The top holds A at 0 and the group at its cap, which leaves B and C one portfolio.
        let top = range.face(&mu, &bounds, true);
        assert_eq!((top.lower[0], top.upper[0]), (0.0, 0.0));
        assert_eq!((top.lower[1], top.upper[1]), (0.0, 1.0));
        assert_eq!((top.rows.lower[0], top.rows.upper[0]), (0.5, 0.5));
        // The bottom is all of A, whichever multipliers the end has. C is held, so the group's
        // total isn't, and the group keeps its limits.
        let bottom = range.face(&mu, &bounds, false);
        assert_eq!(
            feasible_start(&bottom, &mut Steps::default()).unwrap(),
            dvector![1.0, 0.0, 0.0]
        );
        assert_eq!((bottom.lower[2], bottom.upper[2]), (0.0, 0.0));
        assert_eq!(bottom.rows.upper, dvector![0.5]);
        assert_eq!(bottom.rows.lower[0], f64::NEG_INFINITY);
    }

    #[test]
    fn test_a_face_with_groups_leaves_tied_assets_to_the_solver() {
        // A and B tie at the top, so the group on A isn't held there, and minimum variance
        // splits them 2 : 1 up to its cap of 0.6.
        let allocator = Returns::returns_matrix(uncorrelated_returns()).unwrap();
        let mu = [0.0002, 0.0002, 0.0001];
        let grouped = WeightBounds::default().group([0], 0.0, 0.6);
        let bounds = grouped.resolve(allocator.labels()).unwrap();
        let range = ReturnRange::new(
            &DVector::from_row_slice(&mu),
            &bounds,
            &mut Steps::default(),
        )
        .unwrap();
        let top = range.face(&DVector::from_row_slice(&mu), &bounds, true);
        assert_eq!(
            (top.rows.lower[0], top.rows.upper[0]),
            (f64::NEG_INFINITY, 0.6)
        );
        let method = MeanVariance::target_return(0.0002)
            .expected_returns(mu)
            .covariance(CovarianceConfig::default())
            .bounds(grouped);
        assert_weights_close(
            &allocator.allocate(&method).unwrap(),
            &Weights::from(vec![0.6, 0.4, 0.0]),
            1e-12,
        );
    }

    #[test]
    fn test_the_next_asset_from_an_end_with_groups_has_room() {
        // Caps of 0.4, D fixed at 0.4, and A and B at least 0.3 together: the top holds C at
        // 0.3 and B at 0.3, 2.9. D's reduced cost, 0.5, is less than A's, 1, but D has no room
        // above its lower bound, so a target inside moves into A.
        let four: Vec<String> = ["A", "B", "C", "D"].map(String::from).to_vec();
        let bounds = WeightBounds::per_asset(vec![0.0, 0.0, 0.0, 0.4], vec![0.4; 4])
            .group(["A", "B"], 0.3, 1.0)
            .resolve(&four)
            .unwrap();
        let range = ReturnRange::new(
            &dvector![1.0, 2.0, 3.0, 3.5],
            &bounds,
            &mut Steps::default(),
        )
        .unwrap();
        assert!((range.highest - 2.9).abs() < 1e-15);
        assert!(
            (range.tolerances.1 - 3.9e-12).abs() < 1e-24,
            "{}",
            range.tolerances.1
        );
    }

    #[test]
    fn test_the_next_asset_from_an_end_with_groups_can_be_on_a_floor_above_zero() {
        // A at least 0.1, and C at most 0.5: the top holds C at 0.5, B at 0.4 and A at its
        // floor, 2.4, and a target inside moves into A, the only asset at its floor.
        let bounds = WeightBounds::per_asset(vec![0.1, 0.0, 0.0], vec![1.0; 3])
            .group(["C"], 0.0, 0.5)
            .resolve(&three())
            .unwrap();
        let mu = dvector![1.0, 2.0, 3.0];
        let range = ReturnRange::new(&mu, &bounds, &mut Steps::default()).unwrap();
        assert!((range.highest - 2.4).abs() < 1e-15);
        assert!(
            (range.tolerances.1 - 3.4e-12).abs() < 1e-24,
            "{}",
            range.tolerances.1
        );
    }

    #[test]
    fn test_a_start_inside_the_range_with_groups_reaches_the_target() {
        let bounds = WeightBounds::uniform(0.0, 0.6)
            .group(["A", "B"], 0.0, 0.7)
            .resolve(&three())
            .unwrap();
        let mu = dvector![1.0, 2.0, 3.0];
        let problem =
            ReturnRange::target_problem(&mu, bounds.clone(), 2.1, &mut Steps::default()).unwrap();
        assert_eq!(problem.equalities.e.ncols(), 2);
        assert!((mu.dot(&problem.start) - 2.1).abs() < 1e-15);
        assert!(meets(&bounds, &problem.start, 1e-15));
        // At the top, the face, with only the budget.
        let top = ReturnRange::target_problem(&mu, bounds, 2.6, &mut Steps::default()).unwrap();
        assert_eq!(top.equalities.e.ncols(), 1);
    }

    #[test]
    fn test_the_ranges_programs_count_their_pivots() {
        // With a group, each end of the range comes from the simplex method, and so does a
        // start inside it, or at an end the start on its face.
        let bounds = WeightBounds::uniform(0.0, 0.6)
            .group(["A", "B"], 0.0, 0.7)
            .resolve(&three())
            .unwrap();
        let mu = dvector![1.0, 2.0, 3.0];
        let mut steps = Steps::default();
        let range = ReturnRange::new(&mu, &bounds, &mut steps).unwrap();
        let ends = steps.simplex;
        assert!(ends > 0, "{steps:?}");
        range.problem(&mu, bounds.clone(), 2.1, &mut steps).unwrap();
        let inside = steps.simplex;
        assert!(inside > ends, "{steps:?}");
        range.problem(&mu, bounds.clone(), 2.6, &mut steps).unwrap();
        assert!(steps.simplex > inside, "{steps:?}");
        assert_eq!((steps.active_set, steps.newton), (0, 0));
        // A target's problem counts its range's ends and its own start.
        let mut all = Steps::default();
        ReturnRange::target_problem(&mu, bounds, 2.1, &mut all).unwrap();
        assert_eq!(all.simplex, inside);
        // Without groups the ends are filled in order of expected return, and a start is laid
        // along them: no program is solved.
        let plain = WeightBounds::uniform(0.0, 0.6).resolve(&three()).unwrap();
        let mut steps = Steps::default();
        ReturnRange::target_problem(&mu, plain.clone(), 2.1, &mut steps).unwrap();
        let top = ReturnRange::target_problem(&mu, plain, 2.6, &mut steps).unwrap();
        assert_eq!(top.equalities.e.ncols(), 1);
        assert_eq!(steps, Steps::default());
    }

    /// The least variance under `cov` at `target`, an end of the range of `mu` within
    /// `bounds`: the face's solve, restated as the target's own, which is checked to meet its
    /// own conditions within the bounds as they were resolved.
    fn at_an_end(
        cov: &DMatrix<f64>,
        mu: &DVector<f64>,
        bounds: &active_set::Bounds,
        target: f64,
    ) -> Solve {
        let steps = &mut Steps::default();
        let problem = ReturnRange::target_problem(mu, bounds.clone(), target, steps).unwrap();
        let least = variance::least(cov, problem.constraints());
        let (weights, multipliers) =
            long_only_weights(&least, &problem.bounds, problem.start, steps).unwrap();
        let face = Solve {
            problem: least,
            weights: DVector::from_vec(weights),
            multipliers,
        };
        let own = problem.end.expect("an end of the range").restated(face);
        let standing = kkt::standing(&own.problem, &own.weights, &own.multipliers);
        assert!(standing.kkt.within_tolerance(), "{:?}", standing.kkt);
        assert_eq!(own.problem.constraints.lower, bounds.lower);
        assert_eq!(own.problem.constraints.upper, bounds.upper);
        assert_eq!(own.problem.constraints.rows.lower, bounds.rows.lower);
        assert_eq!(own.problem.constraints.rows.upper, bounds.rows.upper);
        assert_eq!(own.problem.constraints.equalities.b[1], target);
        own
    }

    /// Asserts each of `values` is within 1e-12 of `expected`.
    fn assert_each_close(values: &DVector<f64>, expected: &[f64]) {
        assert_eq!(values.len(), expected.len(), "{values:?}");
        for (value, expected) in values.iter().zip(expected) {
            assert!((value - expected).abs() < 1e-12, "{values:?}");
        }
    }

    #[test]
    fn test_a_target_at_an_end_has_the_least_multiplier_that_signs_what_the_face_held() {
        // Uncorrelated unit variances, returns of 0, 2 and 4, and no asset above 0.6. The top
        // is (0, 0.4, 0.6), where the slopes are the weights: B is free, so the face's budget
        // has its 0.4, which leaves −0.4 on A's floor and 0.2 on C's cap, both the wrong sign.
        // B is the margin, and A and C are 2 of return from it, so a multiplier of 0.2 on the
        // target brings A's to 0, and 0.1 would do for C's. The budget's is 0.4 − 0.2 · 2.
        let cov = DMatrix::identity(3, 3);
        let mu = dvector![0.0, 2.0, 4.0];
        let bounds = WeightBounds::uniform(0.0, 0.6).resolve(&three()).unwrap();
        let top = at_an_end(&cov, &mu, &bounds, 3.2);
        assert_each_close(&top.weights, &[0.0, 0.4, 0.6]);
        assert_each_close(&top.multipliers.equalities, &[0.0, 0.2]);
        // The bottom is (0.6, 0.4, 0), with 0.2 on A's cap and −0.4 on C's floor. There the
        // target's multiplier is negative: a unit more of return takes variance off.
        let bottom = at_an_end(&cov, &mu, &bounds, 0.8);
        assert_each_close(&bottom.weights, &[0.6, 0.4, 0.0]);
        assert_each_close(&bottom.multipliers.equalities, &[0.8, -0.2]);
    }

    #[test]
    fn test_a_target_at_an_end_that_is_the_least_variance_costs_nothing() {
        // The same top, under a covariance whose slopes there, (0.6, 0.4, 0.3), already push
        // A onto its floor and C onto its cap: the least variance of all is at the top, the
        // target takes nothing, and the face's multipliers are the target's own.
        let cov = dmatrix![4.0, 1.5, 0.0; 1.5, 1.0, 0.0; 0.0, 0.0, 0.5];
        let mu = dvector![0.0, 2.0, 4.0];
        let bounds = WeightBounds::uniform(0.0, 0.6).resolve(&three()).unwrap();
        let top = at_an_end(&cov, &mu, &bounds, 3.2);
        assert_each_close(&top.weights, &[0.0, 0.4, 0.6]);
        assert_each_close(&top.multipliers.equalities, &[0.4, 0.0]);
    }

    #[test]
    fn test_a_weight_with_equal_bounds_of_its_own_takes_either_sign_at_an_end() {
        // A is 0.1, by its own bounds, so the top is (0.1, 0.3, 0.6), where the slopes are
        // (0.1, 0.3, 0.3). The face leaves −0.2 on A, which either of A's bounds takes, and
        // nothing on C's cap: the target needs no multiplier.
        let cov = DMatrix::from_diagonal(&dvector![1.0, 1.0, 0.5]);
        let mu = dvector![1.0, 2.0, 3.0];
        let bounds = WeightBounds::per_asset(vec![0.1, 0.0, 0.0], vec![0.1, 0.6, 0.6])
            .resolve(&three())
            .unwrap();
        let top = at_an_end(&cov, &mu, &bounds, 2.5);
        assert_each_close(&top.weights, &[0.1, 0.3, 0.6]);
        assert_each_close(&top.multipliers.equalities, &[0.3, 0.0]);
    }

    #[test]
    fn test_an_asset_tied_with_the_margin_keeps_its_multiplier_at_an_end() {
        // B and C both return 2, the margin's, so the top's face leaves them their bounds:
        // B at its cap of 0.3 and C with the rest, at a slope of 2.8, which is the face's
        // budget's. That leaves −2.5 on B's cap, the right sign, which the target's
        // multiplier doesn't reach, and −2.8 on A's floor, which it brings to 0.
        let cov = DMatrix::from_diagonal(&dvector![1.0, 1.0, 4.0]);
        let mu = dvector![1.0, 2.0, 2.0];
        let bounds = WeightBounds::per_asset(vec![0.0; 3], vec![1.0, 0.3, 1.0])
            .resolve(&three())
            .unwrap();
        let top = at_an_end(&cov, &mu, &bounds, 2.0);
        assert_each_close(&top.weights, &[0.0, 0.3, 0.7]);
        assert_each_close(&top.multipliers.equalities, &[-2.8, 2.8]);
    }

    #[test]
    fn test_a_group_held_at_an_end_has_its_multiplier_signed_too() {
        // A at least 0.1, and C at most a half, as the second of two groups: the top is
        // (0.1, 0.4, 0.5), which the simplex method finds with −2 for the budget and −2 for
        // C's group, whose total the face holds, as it holds A.
        let mu = dvector![1.0, 2.0, 4.0];
        let grouped = |limits: (f64, f64)| {
            WeightBounds::per_asset(vec![0.1, 0.0, 0.0], vec![1.0; 3])
                .group(["A", "B"], 0.0, 0.9)
                .group(["C"], limits.0, limits.1)
                .resolve(&three())
                .unwrap()
        };
        let bounds = grouped((0.0, 0.5));
        // Unit variances: B is free at a slope of 0.4, which leaves −0.3 on A's floor and
        // 0.1 on the group's cap. A multiplier of 0.3 on the target signs A's, and the
        // group's has 0.1 − 0.3 · 2.
        let top = at_an_end(&DMatrix::identity(3, 3), &mu, &bounds, 2.9);
        assert_each_close(&top.weights, &[0.1, 0.4, 0.5]);
        assert_each_close(&top.multipliers.equalities, &[-0.2, 0.3]);
        assert_each_close(&top.multipliers.rows, &[0.0, -0.5]);
        // With four times the variance in C, the group's cap is left 1.6, which takes a
        // multiplier of 0.8 on the target: more than A's 0.3.
        let cov = DMatrix::from_diagonal(&dvector![1.0, 1.0, 4.0]);
        let top = at_an_end(&cov, &mu, &bounds, 2.9);
        assert_each_close(&top.multipliers.equalities, &[-1.2, 0.8]);
        assert_each_close(&top.multipliers.rows, &[0.0, 0.0]);
        // A group whose own limits are equal takes either sign, so A's 0.3 is all it needs.
        let top = at_an_end(&cov, &mu, &grouped((0.5, 0.5)), 2.9);
        assert_each_close(&top.multipliers.equalities, &[-0.2, 0.3]);
        assert_each_close(&top.multipliers.rows, &[0.0, 1.0]);
    }

    #[test]
    fn test_a_range_with_groups_only_the_simplex_tolerance_meets_is_infeasible() {
        // A and B at least 0.6, and C and D at least 0.4 + 1e-10: the simplex method accepts
        // both, but no portfolio summing to 1 meets them, as feasible_start finds.
        let four: Vec<String> = ["A", "B", "C", "D"].map(String::from).to_vec();
        let bounds = WeightBounds::default()
            .group(["A", "B"], 0.6, 1.0)
            .group(["C", "D"], 0.4 + 1e-10, 1.0)
            .resolve(&four)
            .unwrap();
        let infeasible = CutupError::InfeasibleGroups { group: None };
        assert_eq!(
            feasible_start(&bounds, &mut Steps::default()).unwrap_err(),
            infeasible
        );
        let mu = dvector![1.0, 2.0, 3.0, 4.0];
        assert_eq!(
            ReturnRange::target_problem(&mu, bounds, 2.5, &mut Steps::default()).err(),
            Some(infeasible)
        );
    }

    #[test]
    fn test_a_reduced_cost_counts_beyond_rounding_of_its_terms() {
        // The first column's reduced cost, 1.5e-9, is within 1e-9 of its terms, 1 and 1, but
        // beyond 1e-9 of their difference. The second's, 3, counts, and its terms, 3, set the
        // floor at 3e-14, which the third's, 2e-14, is within.
        let a = DMatrix::from_row_slice(1, 3, &[1.0, -1.0, 0.0]);
        let y = dvector![1.0 - 1.5e-9];
        let cost = dvector![1.0, 2.0 - 1.5e-9, 2e-14];
        let (reduced, nonzero) = reduced_costs(&cost, &a, &y);
        assert!((reduced[0] - 1.5e-9).abs() < 1e-15);
        assert_eq!(nonzero, [false, true, false]);
        // A cost of 0 with no terms can't count.
        let (_, nonzero) = reduced_costs(&dvector![0.0], &DMatrix::zeros(1, 1), &dvector![0.0]);
        assert_eq!(nonzero, [false]);
    }

    #[test]
    fn test_a_group_on_assets_with_almost_no_variance_isnt_missed() {
        // From the fuzzer: two assets with constant returns, so all their variance is a
        // shrinkage of 1e-309. The solver's scale for them is near 1e-155, and their whole
        // range was within its rounding, so it put everything in one of them, past the
        // group's cap of 0. That's an error now, not weights that miss the group.
        let returns = vec![
            vec![-160.0, -513.0, 24056.0, -1.0, -1.0, -1.0, -1.0, -1.0],
            vec![-1.0; 8],
            vec![-1.0; 8],
            vec![-1.0; 8],
            vec![-1.0, -1.0, -1.0, -1.0, 23901.0, 6749.0, 24250.0, 7680.0],
        ];
        let data = Returns::new(&returns).unwrap();
        let grouped = WeightBounds::default().group([1, 3], 0.0, 0.0);
        let method = MinVariance::default().bounds(grouped).shrinkage(1.4e-309);
        assert_eq!(data.allocate(&method), Err(CutupError::SingularCovariance));
    }

    #[test]
    fn test_a_group_whose_members_end_at_zero_changes_nothing() {
        // From a random search: a target return where a cap that doesn't bind is on assets
        // that end at 0. The solver's slack for the group came back at 4e-33 of rounding,
        // which the final check, measured against the row's own terms, took as all residual.
        let mut rng = SplitMix64::new(129);
        let mut uniform = || rng.uniform();
        let n = 5 + (uniform() * 8.0) as usize;
        let rows: Vec<Vec<f64>> = (0..3 * n)
            .map(|_| {
                let f = uniform() - 0.5;
                (0..n)
                    .map(|i| {
                        let scale = 1.0 + i as f64 / n as f64;
                        0.0003 * i as f64 + 0.01 * f * scale + 0.01 * (uniform() - 0.5)
                    })
                    .collect()
            })
            .collect();
        let data = Returns::new(&rows).unwrap();
        let cap = (1.5 + uniform()) / n as f64;
        let mu: Vec<f64> = (0..n)
            .map(|i| 0.0003 * i as f64 + 0.0002 * uniform())
            .collect();
        let method = |bounds: WeightBounds| {
            MeanVariance::target_return(0.0007182175668002149)
                .expected_returns(mu.clone())
                .bounds(bounds)
        };
        let plain = WeightBounds::uniform(0.0, cap);
        let w = data.allocate(&method(plain.clone())).unwrap();
        let zeros: Vec<usize> = (0..n).filter(|&i| w[i] == 0.0).collect();
        assert_eq!(zeros, [3, 5, 6, 7]);
        let grouped = data
            .allocate(&method(plain.group(zeros, 0.0, 0.3)))
            .unwrap();
        assert_weights_close(&grouped, &w, 1e-12);
    }

    #[test]
    fn test_invalid_bounds_are_rejected() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let n = full_rank_prices().ncols();
        let config = CovarianceConfig::default();
        let solve = |bounds: WeightBounds| {
            allocator.allocate(
                &MinVariance::default()
                    .covariance(config.clone())
                    .bounds(bounds),
            )
        };
        let infeasible = |lower_sum: f64, upper_sum: f64| {
            Err(CutupError::InfeasibleBounds {
                lower_sum,
                upper_sum,
            })
        };

        let caps = 0.9 / n as f64;
        assert_eq!(
            solve(WeightBounds::uniform(0.0, caps)),
            infeasible(0.0, caps * n as f64)
        );
        let floors = 1.1 / n as f64;
        assert_eq!(
            solve(WeightBounds::uniform(floors, 1.0)),
            infeasible(floors * n as f64, n as f64)
        );
        assert_eq!(
            solve(WeightBounds::uniform(-0.1, 1.0)),
            Err(CutupError::InvalidConfig {
                field: "lower_bound",
                value: -0.1
            })
        );
        assert_eq!(
            solve(WeightBounds::uniform(0.3, 0.2)),
            Err(CutupError::InvalidConfig {
                field: "upper_bound",
                value: 0.2
            })
        );
        assert!(matches!(
            solve(WeightBounds::uniform(0.0, f64::NAN)),
            Err(CutupError::InvalidConfig {
                field: "upper_bound",
                ..
            })
        ));
        assert!(matches!(
            solve(WeightBounds::uniform(f64::INFINITY, f64::INFINITY)),
            Err(CutupError::InvalidConfig {
                field: "lower_bound",
                ..
            })
        ));
        assert_eq!(
            solve(WeightBounds::per_asset(vec![0.0; n + 1], vec![1.0; n + 1])),
            Err(CutupError::DimensionMismatch {
                field: "lower_bound",
                expected: n,
                actual: n + 1
            })
        );

        // Caps or floors short of the budget by less than 1e-12 are rescaled onto it, giving
        // equal weights within 1e-12 of each bound.
        for (lower, upper) in [
            (0.0, (1.0 - 5e-13) / n as f64),
            (0.0, (1.0 - 9e-13) / n as f64),
            ((1.0 + 9e-13) / n as f64, 1.0),
        ] {
            let weights = solve(WeightBounds::uniform(lower, upper)).unwrap();
            assert_weights_close(&weights, &Weights::from(vec![1.0 / n as f64; n]), 1e-15);
            for &w in &weights {
                assert!(
                    w >= lower * (1.0 - 1e-12) && w <= upper * (1.0 + 1e-12),
                    "{w}"
                );
            }
        }

        // Within rounding of a budget of 1 is feasible: ten caps of 0.1 sum to just under it.
        let ten = Returns::returns_matrix(DMatrix::from_fn(12, 10, |i, j| {
            ((i * 7 + j * 3) % 11) as f64 * 0.001 - 0.005 + (i == j) as u8 as f64 * 0.01
        }))
        .unwrap();
        let weights = ten
            .allocate(
                &MinVariance::default()
                    .covariance(config.clone())
                    .bounds(WeightBounds::uniform(0.0, 0.1)),
            )
            .unwrap();
        assert_weights_close(&weights, &Weights::from(vec![0.1; 10]), 1e-15);
    }

    #[test]
    fn the_range_ends_hold_each_weight_within_its_cap() {
        // Raised from its floor of 0.195 to its cap of 0.751, the first weight would round to
        // 0.7510000000000001: l + (u − l) isn't u. The highest return's portfolio, and with it a
        // target there, would then be a hair past the cap.
        let bounds = active_set::Bounds::new(dvector![0.195, 0.0], dvector![0.751, 1.0]);
        let mu = dvector![0.002, 0.001];
        let range = ReturnRange::new(&mu, &bounds, &mut Steps::default()).unwrap();
        let Ends::Filled { weights, .. } = &range.ends else {
            panic!("no groups, so the ends are filled");
        };
        assert!(weights.1[0] <= 0.751, "{}", weights.1);
        let m = uncorrelated_returns();
        let rows: Vec<[f64; 2]> = (0..m.nrows()).map(|t| [m[(t, 0)], m[(t, 1)]]).collect();
        let data = Returns::new(&rows).unwrap();
        let method = MeanVariance::target_return(range.highest())
            .expected_returns(mu.as_slice().to_vec())
            .bounds(WeightBounds::per_asset(vec![0.195, 0.0], vec![0.751, 1.0]));
        let top = data.allocate(&method).unwrap();
        assert!(top[0] <= 0.751, "{top:?}");
    }

    #[test]
    fn test_an_asset_raised_to_its_cap_has_no_room_left() {
        // Raised from its floor of 0.011 to its cap of 0.056, the second weight would round to
        // 0.055999999999999994, short of the cap, and pass for the next asset with room. The
        // bottom's rounding would then leave out the first asset's 616.5, which a target just
        // above the bottom moves weight into.
        let bounds = active_set::Bounds::new(dvector![0.0, 0.011, 0.0], dvector![1.0, 0.056, 1.0]);
        let mu = dvector![616.5, -0.001, 0.0];
        let range = ReturnRange::new(&mu, &bounds, &mut Steps::default()).unwrap();
        let Ends::Filled { weights, .. } = &range.ends else {
            panic!("no groups, so the ends are filled");
        };
        assert_eq!(weights.0, dvector![0.0, 0.056, 0.944]);
        assert!(range.tolerances.0 >= 616.5e-12, "{:?}", range.tolerances);
        assert_eq!(range.reachable(range.lowest + 1e-11), Ok(range.lowest));
    }

    #[test]
    fn test_an_asset_raised_by_what_rounding_leaves_of_the_budget_isnt_the_margin() {
        // Ten caps of 0.1 fill the budget, but taken from 1 one at a time they leave 1.4e-16 of
        // it, which the eleventh asset is raised by. As the top's margin, its −1e6, which a
        // target just below the top moves weight into, would be left out of the rounding.
        let n = 11;
        let bounds = active_set::Bounds::new(DVector::zeros(n), DVector::from_element(n, 0.1));
        let mu = DVector::from_fn(n, |i, _| {
            if i == 10 {
                -1e6
            } else {
                0.02 - 0.001 * i as f64
            }
        });
        let range = ReturnRange::new(&mu, &bounds, &mut Steps::default()).unwrap();
        let Ends::Filled {
            weights, margins, ..
        } = &range.ends
        else {
            panic!("no groups, so the ends are filled");
        };
        assert!(
            weights.1[10] > 0.0 && weights.1[10] < 2e-16,
            "{}",
            weights.1
        );
        assert!(
            weights.1.iter().take(10).all(|&w| w == 0.1),
            "{}",
            weights.1
        );
        assert_eq!(margins.1, Some(mu[9]));
        assert!(range.tolerances.1 >= 1e-6, "{:?}", range.tolerances);
        assert_eq!(range.reachable(range.highest - 1e-9), Ok(range.highest));
        // The top itself is still reached, within the caps and the budget.
        let data = Returns::returns_matrix(crate::test_support::factor_returns(n, 30, 3)).unwrap();
        let method = MeanVariance::target_return(range.highest())
            .expected_returns(mu.as_slice().to_vec())
            .bounds(WeightBounds::uniform(0.0, 0.1));
        let top = data.allocate(&method).unwrap();
        assert!(top.iter().take(10).all(|&w| w == 0.1), "{top:?}");
        assert!((top.iter().sum::<f64>() - 1.0).abs() < 1e-15, "{top:?}");
        // What rounding can leave is up to 4 ulps of 1 for each asset, 12 for three. Raised by
        // exactly that, the last asset isn't the margin; by 4 ulps more, it is.
        let ulp = f64::EPSILON;
        let mu = dvector![0.03, 0.02, 0.01];
        let margin = |left: f64| {
            let bounds = active_set::Bounds::new(DVector::zeros(3), dvector![0.5, 0.5 - left, 1.0]);
            let range = ReturnRange::new(&mu, &bounds, &mut Steps::default()).unwrap();
            let Ends::Filled {
                weights, margins, ..
            } = &range.ends
            else {
                panic!("no groups, so the ends are filled");
            };
            assert_eq!(weights.1[2], left);
            margins.1
        };
        assert_eq!(margin(12.0 * ulp), Some(0.02));
        assert_eq!(margin(16.0 * ulp), Some(0.01));
    }
}
