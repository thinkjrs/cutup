//! [`Report`]: the weights of a run with what the run can say about them, from
//! [`Returns::run`].

use crate::certificate::{self, Called, Certified};
use crate::solver::Steps;
use crate::{Allocation, Constraint, CovarianceConfig, CutupError, Returns, WeightBounds, Weights};
use std::fmt;
use std::marker::PhantomData;

#[cfg(feature = "serde")]
mod serde_impl;

/// The tolerance policy: the largest residual, relative to the size of its terms, that still
/// counts as rounding. The solvers' own tests of a step, a pivot or a release are within it.
pub(crate) const TOLERANCE: f64 = 1e-9;

/// A run of a method on the data, from [`Returns::run`]. It ends in the weights alone, with
/// [`Run::weights`], or in a [`Report`] of them, with [`Run::report`].
///
/// # Example
///
/// ```
/// use cutup::{InverseVolatility, Returns, Status};
///
/// let data = Returns::new(&[
///      [ 0.010, -0.020],
///      [-0.004,  0.015],
///      [ 0.007,  0.003],
/// ])?;
/// let run = data.run(&InverseVolatility);
///
/// let report = run.report()?;
/// assert_eq!(report.status(), Status::Rule);
/// assert_eq!(report.weights(), &data.allocate(&InverseVolatility)?);
/// # Ok::<(), cutup::CutupError>(())
/// ```
#[must_use = "a run does nothing until it ends in `weights` or `report`"]
pub struct Run<'a, A: ?Sized> {
    data: &'a Returns,
    method: &'a A,
}

// Not derived: a derive would ask that the method be `Debug` too.
impl<A: ?Sized> fmt::Debug for Run<'_, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Run").finish_non_exhaustive()
    }
}

impl Returns {
    /// Starts a run of `method` on these returns, which ends in its weights, with
    /// [`Run::weights`], or in a [`Report`] of them, with [`Run::report`]. It takes whatever
    /// [`Returns::allocate`] does.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{Hrp, Returns};
    ///
    /// let data = Returns::new(&[
    ///      [ 0.010, -0.020,  0.005],
    ///      [-0.004,  0.015,  0.002],
    ///      [ 0.007,  0.003, -0.006],
    ///      [ 0.002, -0.001,  0.004],
    /// ])?;
    ///
    /// // The weights alone are `allocate`'s, and a report has the same.
    /// let weights = data.run(&Hrp::default()).weights()?;
    /// assert_eq!(weights, data.allocate(&Hrp::default())?);
    /// assert_eq!(data.run(&Hrp::default()).report()?.weights(), &weights);
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn run<'a, A: Allocation + ?Sized>(&'a self, method: &'a A) -> Run<'a, A> {
        Run { data: self, method }
    }
}

impl<A: Allocation + ?Sized> Run<'_, A> {
    /// The weights alone, the same as [`Returns::allocate`] returns.
    ///
    /// # Errors
    ///
    /// As for [`Returns::allocate`].
    pub fn weights(self) -> Result<Weights, CutupError> {
        self.data.allocate(self.method)
    }

    /// The weights with what the run can say about them: a [`Report`]. Its weights are the
    /// ones [`Run::weights`] returns.
    ///
    /// # Errors
    ///
    /// As for [`Returns::allocate`]. A report doesn't fail where the weights alone wouldn't:
    /// what it can't certify, its [status](Report::status) says.
    pub fn report(self) -> Result<Report, CutupError> {
        let mut context = Context { run: PhantomData };
        let Solution {
            weights,
            status,
            certificate,
        } = self.method.solve(self.data, &mut context)?;
        let weights = self.data.checked(weights)?;
        Ok(match certificate {
            Some(Found::Certified(certificate)) => Report {
                weights,
                status,
                objective: Some(certificate.objective),
                iterations: Some(certificate.steps.into()),
                kkt: Some(certificate.kkt),
                binding: certificate.binding,
                warnings: certificate.warnings,
            },
            Some(Found::Converged(converged)) => Report {
                weights,
                status,
                objective: None,
                iterations: Some(converged.steps.into()),
                kkt: Some(Kkt {
                    primal: 0.0,
                    stationarity: converged.residual,
                    dual: 0.0,
                    complementarity: 0.0,
                }),
                binding: Vec::new(),
                warnings: converged.warnings,
            },
            None => Report {
                weights,
                status,
                objective: None,
                iterations: None,
                kkt: None,
                binding: Vec::new(),
                warnings: Vec::new(),
            },
        })
    }
}

/// What a run hands a method's [`solve`](Allocation::solve). It's made only by a run, and
/// holds nothing a method of your own can read: pass it on to a method you wrap.
#[derive(Debug)]
pub struct Context<'a> {
    /// The run's options go here: none yet.
    run: PhantomData<&'a ()>,
}

/// What a method's [`solve`](Allocation::solve) returns: its weights, and for this crate's
/// methods what a [`Report`] says of them.
#[derive(Debug)]
pub struct Solution {
    weights: Weights,
    status: Status,
    certificate: Option<Found>,
}

/// What a method that solves something leaves for its report, beside the weights.
#[derive(Debug)]
enum Found {
    /// A program's optimum, with what certifies it.
    Certified(Certificate),
    /// Where an iteration stopped.
    Converged(Converged),
}

/// What an iterative method leaves for its report: it has no program whose optimum the
/// weights are, so no objective, and nothing binds.
#[derive(Debug)]
struct Converged {
    /// The iteration's steps.
    steps: Steps,
    /// How far the iteration was from standing still where it stopped, relative to the
    /// weights: reported as the stationarity.
    residual: f64,
    /// What the caller should know about the data.
    warnings: Vec<Warning>,
}

/// What a method that solves a program leaves for its report, beside the weights.
#[derive(Debug)]
struct Certificate {
    /// What the method optimized, with its value at the weights.
    objective: Objective,
    /// The steps of every program the method solved.
    steps: Steps,
    /// The residuals of the program's optimality conditions at the weights.
    kkt: Kkt,
    /// The constraints that bind at the weights, each with its shadow price.
    binding: Vec<Binding>,
    /// What the caller should know about the data or the solution.
    warnings: Vec<Warning>,
}

/// A method's report as its solve fills it, and the one way a method of this crate that
/// solves something makes its [`Solution`].
///
/// A solve starts one on its data, counts every program's steps in [`Reporting::steps`], and
/// ends it in [`Reporting::optimum`], with what certifies its weights, or in
/// [`Reporting::converged`]. What the report warns of, and whether its weights are optimal
/// or inexact, are decided here, for every method alike.
#[derive(Debug)]
pub(crate) struct Reporting<'a> {
    data: &'a Returns,
    /// The covariance the method leans on, if it leans on one.
    covariance: Option<&'a CovarianceConfig>,
    steps: Steps,
}

impl<'a> Reporting<'a> {
    /// A report on a method's run on `data`, with no steps taken yet.
    pub(crate) fn new(data: &'a Returns) -> Self {
        Reporting {
            data,
            covariance: None,
            steps: Steps::default(),
        }
    }

    /// For a method that leans on `covariance`: its report warns of what
    /// [`certificate::warnings`] finds in the data and the weights. A method that leans on
    /// none warns of nothing.
    pub(crate) fn leaning_on(mut self, covariance: &'a CovarianceConfig) -> Self {
        self.covariance = Some(covariance);
        self
    }

    /// The steps of every program the method solves, for its solvers to count in.
    pub(crate) fn steps(&mut self) -> &mut Steps {
        &mut self.steps
    }

    /// What the constraints of a problem within `bounds` are called on the data. It finds
    /// whatever is wrong with the bounds, so it's for after the solve, which finds that
    /// first.
    pub(crate) fn called(&self, bounds: Option<&WeightBounds>) -> Result<Called<'a>, CutupError> {
        Called::new(self.data.labels(), bounds)
    }

    /// `weights` as the optimum of a program, with its `objective` there and what
    /// `certified` them: optimal or inexact, as [`Solution::certified`] finds.
    pub(crate) fn optimum(
        self,
        weights: Weights,
        objective: Objective,
        certified: Certified,
    ) -> Solution {
        let Certified {
            kkt,
            binding,
            several,
        } = certified;
        let certificate = Certificate {
            objective,
            steps: self.steps,
            kkt,
            binding,
            warnings: self.warnings(several),
        };
        Solution::certified(weights, certificate)
    }

    /// `weights` an iteration converged to, with the `residual` it stopped at.
    pub(crate) fn converged(self, weights: Weights, residual: f64) -> Solution {
        let warnings = self.warnings(false);
        Solution::converged(weights, self.steps, residual, warnings)
    }

    /// What the report warns of, at weights that are one of `several` or aren't.
    fn warnings(&self, several: bool) -> Vec<Warning> {
        match self.covariance {
            Some(covariance) => certificate::warnings(self.data, covariance, several),
            None if several => vec![Warning::NotUnique],
            None => Vec::new(),
        }
    }
}

impl Solution {
    /// `weights` with nothing to certify them, as a method of your own returns them. Their
    /// report's status is [`Status::Uncertified`].
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{Allocation, Context, CutupError, Returns, Solution, Status, Weights};
    ///
    /// /// Everything in the first asset.
    /// struct First;
    ///
    /// impl Allocation for First {
    ///     fn allocate(&self, data: &Returns) -> Result<Weights, CutupError> {
    ///         let mut weights = vec![0.0; data.labels().len()];
    ///         weights[0] = 1.0;
    ///         Ok(Weights::from(weights))
    ///     }
    ///
    ///     // What the trait does when this is left out.
    ///     fn solve(&self, data: &Returns, _: &mut Context<'_>) -> Result<Solution, CutupError> {
    ///         Ok(Solution::uncertified(self.allocate(data)?))
    ///     }
    /// }
    ///
    /// let data = Returns::new(&[[0.01, 0.03], [0.02, 0.01]])?;
    /// assert_eq!(data.run(&First).report()?.status(), Status::Uncertified);
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    #[must_use]
    pub fn uncertified(weights: Weights) -> Self {
        Solution {
            weights,
            status: Status::Uncertified,
            certificate: None,
        }
    }

    /// `weights` by a rule, with nothing to optimize.
    pub(crate) fn rule(weights: Weights) -> Self {
        Solution {
            weights,
            status: Status::Rule,
            certificate: None,
        }
    }

    /// `weights` with the `certificate` of the program they solve: optimal where its residuals
    /// are within the tolerance policy, and inexact where they aren't, or where its objective
    /// or a shadow price isn't a number.
    ///
    /// At weights past about `1e150` an objective's terms overflow, and two that do cancel to
    /// NaN, though the residuals, which are relative, can still be within the policy. An
    /// optimum that can't say what it reached isn't certified.
    fn certified(weights: Weights, certificate: Certificate) -> Self {
        let unstated = certificate.objective.value().is_nan()
            || certificate
                .binding
                .iter()
                .any(|binding| binding.shadow_price.is_nan());
        let status = if certificate.kkt.within_tolerance() && !unstated {
            Status::Optimal
        } else {
            Status::Inexact
        };
        Solution {
            weights,
            status,
            certificate: Some(Found::Certified(certificate)),
        }
    }

    /// `weights` an iteration converged to, in `steps`, with the `residual` it stopped at.
    fn converged(weights: Weights, steps: Steps, residual: f64, warnings: Vec<Warning>) -> Self {
        Solution {
            weights,
            status: Status::Converged,
            certificate: Some(Found::Converged(Converged {
                steps,
                residual,
                warnings,
            })),
        }
    }
}

/// The weights of a run, with what the run can say about them: how they were found, the
/// objective they reach, the solvers' iterations, how nearly the optimality conditions hold,
/// which constraints bind and what each costs, and warnings. From [`Run::report`].
///
/// With the `serde` feature, a report is an object of its getters, `shadow_price` aside, with
/// what's `None` left out.
///
/// # Examples
///
/// A method that solves a program certifies its weights:
///
/// ```
/// use cutup::{Constraint, MinVariance, Returns, Status, WeightBounds};
///
/// // Three uncorrelated assets: A and B vary alike, and C twice as far.
/// let data = Returns::new(&[
///      [ 0.01,  0.01,  0.02],
///      [-0.01,  0.01, -0.02],
///      [ 0.01, -0.01, -0.02],
///      [-0.01, -0.01,  0.02],
/// ])?
/// .labeled(["A", "B", "C"])?;
/// let method = MinVariance::default().bounds(WeightBounds::uniform(0.0, 0.4));
/// let report = data.run(&method).report()?;
///
/// // The weights `allocate` returns, and that they're an optimum: A and B at their caps.
/// assert_eq!(report.weights(), &data.allocate(&method)?);
/// assert_eq!(report.status(), Status::Optimal);
/// assert!(report.kkt().is_some_and(|kkt| kkt.within_tolerance()));
/// for binding in report.binding() {
///     // "budget: 2.1e-4", "A's cap: 1.1e-4" and "B's cap: 1.1e-4".
///     println!("{}: {:.1e}", binding.constraint(), binding.shadow_price());
/// }
///
/// // A cap's shadow price is the variance saved per unit of weight the cap is raised.
/// let price = report.shadow_price(&Constraint::upper("A")).unwrap();
/// assert!((price - 0.8 * 0.0004 / 3.0).abs() < 1e-15);
/// // C is below its cap, which costs nothing.
/// assert_eq!(report.shadow_price(&Constraint::upper("C")), None);
/// # Ok::<(), cutup::CutupError>(())
/// ```
///
/// A rule has nothing to certify:
///
/// ```
/// use cutup::{EqualWeight, Returns, Status};
///
/// let data = Returns::new(&[
///      [ 0.010, -0.020],
///      [-0.004,  0.015],
///      [ 0.007,  0.003],
/// ])?
/// .labeled(["A", "B"])?;
/// let report = data.run(&EqualWeight).report()?;
///
/// // There's no objective, and no residuals.
/// assert_eq!(report.weights()["B"], 0.5);
/// assert_eq!(report.status(), Status::Rule);
/// assert!(!report.status().is_optimal());
/// assert!(report.objective().is_none() && report.kkt().is_none());
/// assert!(report.binding().is_empty() && report.warnings().is_empty());
/// # Ok::<(), cutup::CutupError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS), ts(as = "serde_impl::Wire"))]
pub struct Report {
    weights: Weights,
    status: Status,
    objective: Option<Objective>,
    iterations: Option<Iterations>,
    kkt: Option<Kkt>,
    binding: Vec<Binding>,
    warnings: Vec<Warning>,
}

impl Report {
    /// The weights, as [`Returns::allocate`] returns them.
    #[must_use]
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// How the weights were found, and so what the report certifies.
    #[must_use]
    pub fn status(&self) -> Status {
        self.status
    }

    /// What the method optimized, with its value at the weights, or `None` for a method that
    /// optimizes nothing, or one of your own.
    #[must_use]
    pub fn objective(&self) -> Option<Objective> {
        self.objective
    }

    /// The solvers' steps, in all and by solver, summed over every program the method solved,
    /// or `None` for a rule and for a method of your own.
    #[must_use]
    pub fn iterations(&self) -> Option<Iterations> {
        self.iterations
    }

    /// How nearly the optimality conditions hold at the weights, or `None` where there are
    /// none to check.
    ///
    /// For [`MaxSharpe`](crate::MaxSharpe) and
    /// [`MaxDiversification`](crate::MaxDiversification) they're the conditions of the problem
    /// each solves once it's scaled, the least variance at a numerator of 1, at the weights
    /// before they're scaled to sum to 1.
    ///
    /// For [`MinCvar`](crate::MinCvar) they're in the weights alone: the conditions of the
    /// least, over the portfolios, of the slope the tail gives the CVaR at the weights, with
    /// the tail's own. What the tail's weights are off summing to 1 by counts in stationarity.
    /// A weight of the tail outside its bounds counts as a multiplier of the wrong sign, and
    /// so does what the tail makes past the weights' CVaR. What it makes short of that CVaR
    /// counts as slack. Both of those are measured against the terms the worst periods sum,
    /// which a hedge's CVaR is far less than.
    ///
    /// [`MinMad`](crate::MinMad)'s are the same, with the weighting of the periods its linear
    /// program ends with in the tail's place: the side of the mean each period's return is
    /// on, or with a threshold whether it falls short of it, and nothing to sum to.
    ///
    /// [`MinCdar`](crate::MinCdar)'s are those of its last round of cuts, which stand in the
    /// periods' place: the CDaR is nowhere less than the largest of them, and that round's
    /// multipliers weigh them as a tail weighs the periods. The weights are the best the
    /// rounds found, and what the weighed cuts make short of their CDaR counts as slack.
    ///
    /// For [`RiskParity`](crate::RiskParity) there are no such conditions, and one residual,
    /// the stationarity: how far another step of Newton's method would have moved any weight,
    /// relative to that weight, as measured before its last step, which only lowers it. The
    /// other three are 0.
    #[must_use]
    pub fn kkt(&self) -> Option<Kkt> {
        self.kkt
    }

    /// The constraints that bind at the weights, each with its shadow price, in a fixed
    /// order: the budget, a target, a turnover cap, each group in the order it was added, and
    /// each asset's floor and cap in the assets' order.
    ///
    /// A constraint binds where it holds within the tolerance the [residuals](Report::kkt)
    /// are held to. So one that holds without pushing on the weights binds at a price of
    /// zero, and one whose two limits are equal binds at both. An asset's cap is listed only
    /// where the bounds give it one: what the other assets' floors leave it of the budget is
    /// no limit of its own to relax.
    ///
    /// Where more constraints hold the weights than it takes, more than one set of prices
    /// certifies them, and the one listed is the one the solver ends with: see
    /// [`Binding::shadow_price`].
    ///
    /// [`MaxSharpe`](crate::MaxSharpe) and [`MaxDiversification`](crate::MaxDiversification)
    /// list the budget and, long-only, each asset at its floor of 0, priced in the ratio. A
    /// diversification ratio is the same at any multiple of the weights, so its budget's
    /// price is zero. A Sharpe ratio's is the risk-free rate over the portfolio's volatility:
    /// a unit more to invest isn't charged the rate again.
    #[must_use]
    pub fn binding(&self) -> &[Binding] {
        &self.binding
    }

    /// The shadow price of `constraint`, or `None` if it doesn't bind.
    #[must_use]
    pub fn shadow_price(&self, constraint: &Constraint) -> Option<f64> {
        self.binding
            .iter()
            .find(|binding| &binding.constraint == constraint)
            .map(|binding| binding.shadow_price)
    }

    /// What the caller should know about the data or the solution.
    #[must_use]
    pub fn warnings(&self) -> &[Warning] {
        &self.warnings
    }
}

/// How a report's weights were found, and so what the report certifies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS))]
#[non_exhaustive]
pub enum Status {
    /// A quadratic or linear program solved exactly, with its optimality conditions holding
    /// within the tolerance policy: [`Kkt::within_tolerance`]. Its objective and its shadow
    /// prices are numbers, though one past `f64::MAX` is infinite.
    Optimal,
    /// A quadratic or linear program whose solver finished with residuals past the tolerance
    /// policy, as an ill-conditioned covariance can leave them, or whose objective or a shadow
    /// price overflowed to NaN, as weights past about `1e150` can leave them. The weights are
    /// still the ones [`Returns::allocate`] returns. The rest is reported as found, and is
    /// good only to the residuals [`Report::kkt`] shows.
    Inexact,
    /// An iterative method stopped at its tolerance: [`RiskParity`](crate::RiskParity). The
    /// weights aren't a program's optimum, so the report has no objective and nothing binds.
    /// [`Report::kkt`] says how near the iteration was to standing still.
    Converged,
    /// Weights by a rule, with nothing to optimize: [`EqualWeight`](crate::EqualWeight),
    /// [`InverseVolatility`](crate::InverseVolatility),
    /// [`InverseVariance`](crate::InverseVariance), [`Hrp`](crate::Hrp) and
    /// [`Herc`](crate::Herc).
    Rule,
    /// A method of your own, which the crate can't check.
    Uncertified,
}

impl Status {
    /// Whether the weights are a certified optimum: true for [`Status::Optimal`] alone.
    #[must_use]
    pub fn is_optimal(self) -> bool {
        self == Status::Optimal
    }
}

/// The steps the solvers took in a run, in all and by solver, summed over every program the
/// method solved. A program solved directly, as a long-short portfolio's is, takes none.
///
/// The counts are the same for the same input on the same target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "ts-rs",
    derive(ts_rs::TS),
    ts(as = "serde_impl::IterationsWire")
)]
pub struct Iterations {
    active_set: u64,
    simplex: u64,
    newton: u64,
}

impl From<Steps> for Iterations {
    fn from(steps: Steps) -> Self {
        Iterations {
            active_set: steps.active_set,
            simplex: steps.simplex,
            newton: steps.newton,
        }
    }
}

impl Iterations {
    /// Every solver's steps together.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.active_set
            .saturating_add(self.simplex)
            .saturating_add(self.newton)
    }

    /// The active-set method's steps, on the quadratic programs.
    #[must_use]
    pub fn active_set(&self) -> u64 {
        self.active_set
    }

    /// The simplex method's pivots, on the linear programs.
    #[must_use]
    pub fn simplex(&self) -> u64 {
        self.simplex
    }

    /// Newton's method's steps, for [`RiskParity`](crate::RiskParity).
    #[must_use]
    pub fn newton(&self) -> u64 {
        self.newton
    }
}

/// What a method optimized, with its value at the weights. A turnover penalty counts in the
/// objective it's set on, as the method optimizes it.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(
    feature = "ts-rs",
    derive(ts_rs::TS),
    ts(tag = "kind", content = "value", rename_all = "snake_case")
)]
#[non_exhaustive]
pub enum Objective {
    /// The variance `wᵀΣw`, minimized. It's never below 0: at weights that leave no
    /// variance, the rounding of the sum is of either sign, and what falls below is 0.
    Variance(f64),
    /// The expected return less the risk aversion times half the variance, less any
    /// transaction costs: maximized.
    Utility(f64),
    /// The expected return `μᵀw`, maximized at a target volatility.
    ExpectedReturn(f64),
    /// The Sharpe ratio, maximized.
    SharpeRatio(f64),
    /// The diversification ratio, maximized.
    DiversificationRatio(f64),
    /// The conditional value at risk, minimized.
    Cvar(f64),
    /// The mean absolute deviation, or with a threshold the mean shortfall below it:
    /// minimized.
    Mad(f64),
    /// The conditional drawdown at risk, minimized.
    Cdar(f64),
}

impl Objective {
    /// A variance for a report to state: `value`, or 0 where it's below. A variance is no
    /// less, with any turnover penalty that counts in it, and at weights that leave none the
    /// rounding of its sum is of either sign.
    pub(crate) fn variance(value: f64) -> Self {
        Objective::Variance(value.clamp(0.0, f64::INFINITY))
    }

    /// The objective's value at the weights.
    #[must_use]
    pub fn value(self) -> f64 {
        match self {
            Objective::Variance(value)
            | Objective::Utility(value)
            | Objective::ExpectedReturn(value)
            | Objective::SharpeRatio(value)
            | Objective::DiversificationRatio(value)
            | Objective::Cvar(value)
            | Objective::Mad(value)
            | Objective::Cdar(value) => value,
        }
    }
}

/// The residuals of the optimality conditions at a report's weights: how far each is from
/// holding, relative to the size of its terms, so that one tolerance fits a problem of any
/// scale.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS))]
pub struct Kkt {
    pub(crate) primal: f64,
    pub(crate) stationarity: f64,
    pub(crate) dual: f64,
    pub(crate) complementarity: f64,
}

impl Kkt {
    /// The largest violation of a constraint.
    #[must_use]
    pub fn primal(&self) -> f64 {
        self.primal
    }

    /// The largest component of the Lagrangian's gradient.
    #[must_use]
    pub fn stationarity(&self) -> f64 {
        self.stationarity
    }

    /// The largest multiplier with the wrong sign.
    #[must_use]
    pub fn dual(&self) -> f64 {
        self.dual
    }

    /// The largest product of a multiplier and its constraint's slack.
    #[must_use]
    pub fn complementarity(&self) -> f64 {
        self.complementarity
    }

    /// Whether all four are within the tolerance policy, `1e-9`: what makes a solve
    /// [`Status::Optimal`], where its objective and its shadow prices are numbers. A residual
    /// that's NaN isn't.
    #[must_use]
    pub fn within_tolerance(&self) -> bool {
        [
            self.primal,
            self.stationarity,
            self.dual,
            self.complementarity,
        ]
        .into_iter()
        .all(|residual| residual <= TOLERANCE)
    }
}

/// A constraint that binds at a report's weights, with its shadow price.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS))]
pub struct Binding {
    constraint: Constraint,
    shadow_price: f64,
}

impl Binding {
    /// `constraint` with its `shadow_price`, a price of zero without a minus sign.
    pub(crate) fn new(constraint: Constraint, shadow_price: f64) -> Self {
        Binding {
            constraint,
            shadow_price: shadow_price + 0.0,
        }
    }

    /// The constraint.
    #[must_use]
    pub fn constraint(&self) -> &Constraint {
        &self.constraint
    }

    /// The constraint's shadow price, in the objective's units per unit of the constraint's
    /// quantity: weight for a bound, a group, the budget and turnover, return for a target
    /// return, and volatility for a target volatility.
    ///
    /// - **For an inequality,** the improvement in the objective per unit the limit is
    ///   relaxed, which is never negative. A target volatility is one: it's listed where the
    ///   volatility is at it, and not at the least volatility there is, where one portfolio
    ///   is left and a unit more would add return without limit. Nothing is priced there.
    /// - **For an equality,** the budget or a target, the change in the objective per unit
    ///   the target rises, with its sign. A target return at the highest or the lowest its
    ///   bounds allow can move one way only, and its price is the change per unit from inside
    ///   that range. For [`MinCvar`](crate::MinCvar), [`MinMad`](crate::MinMad) and
    ///   [`MinCdar`](crate::MinCdar) it's the price the linear program ends with there, the
    ///   last round's for CDaR, which is one of those it can have. For
    ///   [`MinMad::downside`](crate::MinMad::downside) the budget's price is at a threshold
    ///   that stays where it is. With transaction costs a target return is a floor on the
    ///   return net of them, and binds only where the net return is at it.
    ///
    /// Some optima have more than one set of prices: a vertex that more constraints hold than
    /// it takes, or weights that costs hold where they are. The prices reported are then the
    /// multipliers the solver ends with. That's one set that certifies the optimum, and the
    /// same one whenever the same input is run on the same target. Nothing picks the least
    /// or the greatest of them, so a price is only one of those its constraint can have: no
    /// less than what a unit of relaxing it gains, which may be nothing, and no more than
    /// what a unit of tightening it loses.
    #[must_use]
    pub fn shadow_price(&self) -> f64 {
        self.shadow_price
    }
}

/// What a report's caller should know about the data or the solution.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "ts-rs",
    derive(ts_rs::TS),
    ts(tag = "kind", rename_all = "snake_case")
)]
#[non_exhaustive]
pub enum Warning {
    /// No more periods than assets, so the sample covariance is singular, and a method that
    /// inverts it leans on shrinkage or on the solver's handling of a singular matrix. It's
    /// reported for a covariance estimated from the returns, whatever the estimate, and not
    /// for a [given matrix](crate::CovarianceConfig::matrix), which the periods have no part
    /// in. A [Black-Litterman posterior](crate::BlackLitterman::posterior_covariance) is held
    /// as a given matrix, so it isn't reported for one either, though that's singular
    /// wherever the covariance it comes from is.
    TooFewPeriods {
        /// The number of periods.
        periods: usize,
        /// The number of assets.
        assets: usize,
    },
    /// Other portfolios reach the same objective, so these weights are one of several. It's
    /// reported where the solver's own measure can tell.
    ///
    /// For a quadratic program, that's a direction of zero curvature among the weights
    /// nothing holds where they are, one that keeps the budget, a target, each group at a
    /// limit and a turnover cap that has a price. A step along it changes nothing the method
    /// optimizes. Not every such optimum is told: a weight at a limit that could leave it at
    /// no cost isn't looked at.
    ///
    /// For [`MinCvar`](crate::MinCvar), [`MinMad`](crate::MinMad) and
    /// [`MinCdar`](crate::MinCdar), whose measures are made of linear pieces, it's a step
    /// from the weights that keeps them a portfolio and adds nothing to the measure. A weight
    /// that leaves a limit at no cost is such a step, so that's told too. The step is found
    /// by a small linear program, to its rounding: losses, deviations or drawdowns within a
    /// billionth of each other count as equal, and a portfolio that's only nearly as good
    /// isn't told. Where most of the measure is level at the weights, as with an asset that
    /// never moves over hundreds of periods, that program would be large, and it isn't
    /// solved: such a report doesn't warn.
    NotUnique,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EqualWeight, Herc, Hrp, InverseVariance, InverseVolatility, MinVariance};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    fn data() -> Returns {
        Returns::new(&[
            [0.010, -0.020, 0.005],
            [-0.004, 0.015, 0.002],
            [0.007, 0.003, -0.006],
            [0.002, -0.001, 0.004],
            [-0.003, 0.006, 0.001],
        ])
        .unwrap()
        .labeled(["A", "B", "C"])
        .unwrap()
    }

    /// A report with every part filled in, as no method fills it yet.
    pub(super) fn full() -> Report {
        Report {
            weights: data().weights(vec![0.5, 0.3, 0.2]),
            status: Status::Optimal,
            objective: Some(Objective::Variance(1.25e-4)),
            iterations: Some(Iterations {
                active_set: 5,
                simplex: 2,
                newton: 3,
            }),
            kkt: Some(Kkt {
                primal: 1e-17,
                stationarity: 2e-16,
                dual: 4e-17,
                complementarity: 3e-18,
            }),
            binding: vec![
                Binding {
                    constraint: Constraint::Budget,
                    shadow_price: -2.5e-4,
                },
                Binding {
                    constraint: Constraint::group_upper("paid"),
                    shadow_price: 2.1e-5,
                },
            ],
            warnings: vec![
                Warning::TooFewPeriods {
                    periods: 5,
                    assets: 7,
                },
                Warning::NotUnique,
            ],
        }
    }

    /// A method of the caller's own: everything in one asset.
    struct AllIn(usize);

    impl Allocation for AllIn {
        fn allocate(&self, data: &Returns) -> Result<Weights, CutupError> {
            let n = data.labels().len();
            let weights: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i == self.0))).collect();
            Ok(Weights::from(weights))
        }
    }

    #[test]
    fn a_runs_weights_are_allocates() {
        let data = data();
        for method in [
            &MinVariance::default() as &dyn Allocation,
            &Hrp::default(),
            &AllIn(1),
        ] {
            let weights = data.allocate(method).unwrap();
            assert_eq!(data.run(method).weights().unwrap(), weights);
            // Labeled with the data's labels, as `allocate` labels them.
            let report = data.run(method).report().unwrap();
            assert_eq!(report.weights(), &weights);
            assert_eq!(report.weights().labels(), ["A", "B", "C"]);
        }
    }

    #[test]
    fn a_rule_reports_as_a_rule_and_a_method_of_ones_own_as_uncertified() {
        let data = data();
        let rules: [&dyn Allocation; 5] = [
            &EqualWeight,
            &InverseVolatility,
            &InverseVariance,
            &Hrp::default(),
            &Herc::default(),
        ];
        for rule in rules {
            let report = data.run(rule).report().unwrap();
            assert_eq!(report.status(), Status::Rule);
            // Nothing was optimized, so there's nothing else to say.
            assert_eq!(report.objective(), None);
            assert_eq!(report.iterations(), None);
            assert_eq!(report.kkt(), None);
            assert!(report.binding().is_empty() && report.warnings().is_empty());
        }
        let report = data.run(&AllIn(0)).report().unwrap();
        assert_eq!(report.status(), Status::Uncertified);
        assert_eq!(report.weights().as_slice(), [1.0, 0.0, 0.0]);
        assert_eq!(report.objective(), None);
        assert_eq!(report.iterations(), None);
        assert_eq!(report.kkt(), None);
        assert!(report.binding().is_empty() && report.warnings().is_empty());
    }

    #[test]
    fn a_method_behind_a_reference_or_in_a_box_reports_as_itself() {
        let data = data();
        let boxed: Box<dyn Allocation> = Box::new(InverseVolatility);
        assert_eq!(data.run(&boxed).report().unwrap().status(), Status::Rule);
        let by_reference: &dyn Allocation = &InverseVolatility;
        assert_eq!(
            data.run(by_reference).report().unwrap().status(),
            Status::Rule
        );
        assert_eq!(
            data.run(&by_reference).report().unwrap().status(),
            Status::Rule
        );
        assert_eq!(
            data.run(&&InverseVolatility).report().unwrap().status(),
            Status::Rule
        );
        // And a method of one's own stays uncertified through both.
        let own: Box<dyn Allocation> = Box::new(AllIn(2));
        assert_eq!(
            data.run(&own).report().unwrap().status(),
            Status::Uncertified
        );
        assert_eq!(
            data.run(&&AllIn(2)).report().unwrap().status(),
            Status::Uncertified
        );
    }

    #[test]
    fn a_report_fails_only_where_the_weights_would() {
        /// Weights of the wrong length, or not finite, which `allocate` refuses.
        struct Fixed(Vec<f64>);

        impl Allocation for Fixed {
            fn allocate(&self, _: &Returns) -> Result<Weights, CutupError> {
                Ok(Weights::from(self.0.clone()))
            }
        }

        let data = data();
        for method in [
            Fixed(vec![0.5, 0.5]),
            Fixed(vec![0.5, f64::NAN, 0.5]),
            Fixed(vec![f64::INFINITY, 0.0, 0.0]),
        ] {
            let error = data.allocate(&method).unwrap_err();
            assert_eq!(data.run(&method).weights(), Err(error.clone()));
            assert_eq!(data.run(&method).report(), Err(error));
        }
        assert_eq!(
            data.run(&Fixed(vec![0.5, 0.5])).report(),
            Err(CutupError::DimensionMismatch {
                field: "weights",
                expected: 3,
                actual: 2
            })
        );
        // A method's own error comes through as it is.
        let error = data.allocate(&MinVariance::default().shrinkage(2.0));
        assert!(error.is_err());
        assert_eq!(
            data.run(&MinVariance::default().shrinkage(2.0))
                .report()
                .map(|report| report.weights().clone()),
            error
        );
    }

    #[test]
    fn a_report_has_each_part_it_was_given() {
        let report = full();
        assert_eq!(report.weights().as_slice(), [0.5, 0.3, 0.2]);
        assert_eq!(report.status(), Status::Optimal);
        assert_eq!(report.objective(), Some(Objective::Variance(1.25e-4)));
        let iterations = report.iterations().unwrap();
        assert_eq!(
            (
                iterations.active_set(),
                iterations.simplex(),
                iterations.newton()
            ),
            (5, 2, 3)
        );
        assert_eq!(iterations.total(), 10);
        let kkt = report.kkt().unwrap();
        assert_eq!(
            (
                kkt.primal(),
                kkt.stationarity(),
                kkt.dual(),
                kkt.complementarity()
            ),
            (1e-17, 2e-16, 4e-17, 3e-18)
        );
        assert_eq!(report.binding().len(), 2);
        assert_eq!(
            report.binding()[1].constraint(),
            &Constraint::group_upper("paid")
        );
        assert_eq!(report.binding()[1].shadow_price(), 2.1e-5);
        assert_eq!(
            report.warnings(),
            [
                Warning::TooFewPeriods {
                    periods: 5,
                    assets: 7
                },
                Warning::NotUnique
            ]
        );
    }

    #[test]
    fn a_certified_solution_reports_its_certificate() {
        /// A method that says what `full` reports, of its own weights.
        struct Certified(f64);

        impl Allocation for Certified {
            fn allocate(&self, data: &Returns) -> Result<Weights, CutupError> {
                Ok(data.weights(vec![0.5, 0.3, 0.2]))
            }

            fn solve(&self, data: &Returns, _: &mut Context<'_>) -> Result<Solution, CutupError> {
                let report = full();
                let certificate = Certificate {
                    objective: report.objective.unwrap(),
                    steps: Steps {
                        active_set: 5,
                        simplex: 2,
                        newton: 3,
                    },
                    kkt: Kkt {
                        stationarity: self.0,
                        ..report.kkt.unwrap()
                    },
                    binding: report.binding,
                    warnings: report.warnings,
                };
                Ok(Solution::certified(self.allocate(data)?, certificate))
            }
        }

        // With residuals within the tolerance policy, the weights are optimal, and the report
        // is every part of the certificate.
        let data = data();
        assert_eq!(data.run(&Certified(2e-16)).report(), Ok(full()));
        // At the policy's limit they still are, and just past it they're inexact, with the
        // rest as it was found.
        let at = data.run(&Certified(TOLERANCE)).report().unwrap();
        assert_eq!(at.status(), Status::Optimal);
        let past = data.run(&Certified(1.1e-9)).report().unwrap();
        assert_eq!(past.status(), Status::Inexact);
        assert_eq!(past.kkt().unwrap().stationarity(), 1.1e-9);
        assert_eq!(
            (past.objective(), past.binding()),
            (full().objective(), full().binding())
        );
        assert_eq!(
            (past.iterations(), past.warnings()),
            (full().iterations(), full().warnings())
        );
    }

    #[test]
    fn an_optimum_states_its_objective_and_its_prices() {
        /// A method with residuals within the policy, this objective and this price of the
        /// budget.
        struct Stated(f64, f64);

        impl Allocation for Stated {
            fn allocate(&self, data: &Returns) -> Result<Weights, CutupError> {
                Ok(data.weights(vec![0.5, 0.3, 0.2]))
            }

            fn solve(&self, data: &Returns, _: &mut Context<'_>) -> Result<Solution, CutupError> {
                let report = full();
                let certificate = Certificate {
                    objective: Objective::Utility(self.0),
                    steps: Steps::default(),
                    kkt: report.kkt.unwrap(),
                    binding: vec![
                        Binding::new(Constraint::Budget, self.1),
                        Binding::new(Constraint::lower("A"), 0.0),
                    ],
                    warnings: Vec::new(),
                };
                Ok(Solution::certified(self.allocate(data)?, certificate))
            }
        }

        let data = data();
        let status = |objective, price| {
            let report = data.run(&Stated(objective, price)).report().unwrap();
            assert!(report.kkt().unwrap().within_tolerance());
            report.status()
        };
        // Numbers, and ones past `f64::MAX`, are an optimum's to state.
        assert_eq!(status(0.25, -1.5), Status::Optimal);
        assert_eq!(status(f64::INFINITY, f64::NEG_INFINITY), Status::Optimal);
        // An objective that isn't a number isn't, and neither is one price that isn't, with
        // the residuals as they were.
        assert_eq!(status(f64::NAN, -1.5), Status::Inexact);
        assert_eq!(status(0.25, f64::NAN), Status::Inexact);
        assert_eq!(status(f64::NAN, f64::NAN), Status::Inexact);
    }

    #[test]
    fn a_price_of_zero_has_no_minus_sign() {
        let price = |price: f64| Binding::new(Constraint::Budget, price).shadow_price();
        assert!(price(-0.0).is_sign_positive());
        assert_eq!((price(-2.5), price(2.5)), (-2.5, 2.5));
    }

    #[test]
    fn a_shadow_price_is_its_constraints_alone() {
        let report = full();
        assert_eq!(report.shadow_price(&Constraint::Budget), Some(-2.5e-4));
        assert_eq!(
            report.shadow_price(&Constraint::group_upper("paid")),
            Some(2.1e-5)
        );
        // The other side of the group, an asset of the same name and a constraint that isn't
        // there don't bind.
        for other in [
            Constraint::group_lower("paid"),
            Constraint::upper("paid"),
            Constraint::Turnover,
        ] {
            assert_eq!(report.shadow_price(&other), None, "{other}");
        }
    }

    #[test]
    fn only_optimal_is_optimal() {
        assert!(Status::Optimal.is_optimal());
        for status in [
            Status::Inexact,
            Status::Converged,
            Status::Rule,
            Status::Uncertified,
        ] {
            assert!(!status.is_optimal(), "{status:?}");
        }
    }

    #[test]
    fn the_total_is_every_solvers_steps_and_never_overflows() {
        let steps = |active_set, simplex, newton| Iterations {
            active_set,
            simplex,
            newton,
        };
        assert_eq!(steps(0, 0, 0).total(), 0);
        assert_eq!(steps(3, 0, 0).total(), 3);
        assert_eq!(steps(0, 4, 0).total(), 4);
        assert_eq!(steps(0, 0, 5).total(), 5);
        assert_eq!(steps(3, 4, 5).total(), 12);
        assert_eq!(steps(u64::MAX, 1, 1).total(), u64::MAX);
        assert_eq!(steps(1, u64::MAX - 1, 1).total(), u64::MAX);
    }

    #[test]
    fn a_variance_that_rounding_left_below_zero_is_reported_as_zero() {
        assert_eq!(Objective::variance(-4e-20), Objective::Variance(0.0));
        assert_eq!(Objective::variance(0.0), Objective::Variance(0.0));
        assert_eq!(Objective::variance(1.25e-4), Objective::Variance(1.25e-4));
        let infinite = Objective::variance(f64::INFINITY);
        assert_eq!(infinite, Objective::Variance(f64::INFINITY));
        // One that isn't a number isn't made out to be one.
        assert!(Objective::variance(f64::NAN).value().is_nan());
    }

    #[test]
    fn an_objective_has_its_value_whatever_it_is() {
        for (objective, value) in [
            (Objective::Variance(1.0), 1.0),
            (Objective::Utility(-2.0), -2.0),
            (Objective::ExpectedReturn(3.0), 3.0),
            (Objective::SharpeRatio(4.0), 4.0),
            (Objective::DiversificationRatio(5.0), 5.0),
            (Objective::Cvar(6.0), 6.0),
            (Objective::Mad(7.0), 7.0),
            (Objective::Cdar(8.0), 8.0),
        ] {
            assert_eq!(objective.value(), value, "{objective:?}");
        }
    }

    #[test]
    fn the_residuals_are_within_tolerance_only_if_each_is() {
        let kkt = |residuals: [f64; 4]| Kkt {
            primal: residuals[0],
            stationarity: residuals[1],
            dual: residuals[2],
            complementarity: residuals[3],
        };
        assert!(kkt([0.0; 4]).within_tolerance());
        // At the policy's limit, and one ulp past it, for each residual in turn.
        let past = TOLERANCE * (1.0 + f64::EPSILON);
        assert!(kkt([TOLERANCE; 4]).within_tolerance());
        for which in 0..4 {
            let mut residuals = [TOLERANCE; 4];
            residuals[which] = past;
            assert!(!kkt(residuals).within_tolerance(), "{which}");
            residuals[which] = f64::NAN;
            assert!(!kkt(residuals).within_tolerance(), "{which}");
            residuals[which] = f64::INFINITY;
            assert!(!kkt(residuals).within_tolerance(), "{which}");
        }
    }

    #[test]
    fn a_run_prints_without_its_method() {
        assert_eq!(format!("{:?}", data().run(&AllIn(0))), "Run { .. }");
    }
}
