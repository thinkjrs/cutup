//! Problems whose optimum is a degenerate vertex: more constraints hold there than it takes
//! to pin it down, so more than one set of shadow prices certifies it. `tests/degenerate.rs`
//! checks the prices a report gives there, and `tests/golden.rs` records them.

// Each of the two tests uses its own part of this.
#![allow(dead_code)]

use cutup::{
    Allocation, Constraint, CovarianceConfig, MeanVariance, MinCdar, MinCvar, MinMad, MinVariance,
    Returns, WeightBounds,
};

/// Three assets over eight periods: A varies least, B a little more, and C several times as
/// far, along with both.
pub fn data() -> Returns {
    Returns::new(&[
        [0.010, 0.012, 0.060],
        [-0.008, -0.014, -0.050],
        [0.006, 0.010, 0.045],
        [-0.004, -0.009, -0.055],
        [0.007, 0.011, 0.050],
        [-0.009, -0.006, -0.040],
        [0.005, 0.013, 0.035],
        [-0.006, -0.012, -0.045],
    ])
    .and_then(|data| data.labeled(["A", "B", "C"]))
    .expect("the returns are valid input")
}

/// The limits that meet at the vertex: A's cap, a second cap, and C's floor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    pub a: f64,
    pub second: f64,
    pub c: f64,
}

/// The weights every case has at its vertex, in the assets' order.
pub const WEIGHTS: [f64; 3] = [0.45, 0.45, 0.1];

impl Limits {
    /// These limits with the one at `index` moved by `step`.
    pub fn moved(self, index: usize, step: f64) -> Limits {
        let mut limits = self;
        match index {
            0 => limits.a += step,
            1 => limits.second += step,
            _ => limits.c += step,
        }
        limits
    }
}

/// What the second cap is on: B, or A and C together as a group.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Second {
    Asset,
    Group,
}

impl Second {
    /// The limits that meet at [`WEIGHTS`]. With the budget, four constraints hold three
    /// weights there: A and B at their caps and C at its floor use exactly the budget, and A
    /// at its cap with C at its floor are exactly what the group may hold.
    pub fn vertex(self) -> Limits {
        let second = match self {
            Second::Asset => 0.45,
            Second::Group => 0.55,
        };
        Limits {
            a: 0.45,
            second,
            c: 0.1,
        }
    }

    fn bounds(self, limits: Limits) -> WeightBounds {
        let floors = [0.0, 0.0, limits.c];
        match self {
            Second::Asset => WeightBounds::per_asset(floors, [limits.a, limits.second, 1.0]),
            Second::Group => WeightBounds::per_asset(floors, [limits.a, 1.0, 1.0]).named_group(
                "ends",
                ["A", "C"],
                0.0,
                limits.second,
            ),
        }
    }

    /// The three limits by name, in the order of [`Limits::moved`]'s index. Each is `true`
    /// if relaxing it raises it, as a cap's does.
    pub fn constraints(self) -> [(Constraint, bool); 3] {
        let second = match self {
            Second::Asset => Constraint::upper("B"),
            Second::Group => Constraint::group_upper("ends"),
        };
        [
            (Constraint::upper("A"), true),
            (second, true),
            (Constraint::lower("C"), false),
        ]
    }
}

/// A method within limits, by name.
pub struct Case {
    pub name: String,
    pub second: Second,
    pub method: Box<dyn Allocation>,
}

/// Every method that prices its bounds, at each vertex: [`cases_within`] its limits.
pub fn cases() -> Vec<Case> {
    cases_within(|second| second.vertex())
}

/// Every method that prices its bounds, with the second cap set each way, within the limits
/// `limits` gives for it.
pub fn cases_within(limits: impl Fn(Second) -> Limits) -> Vec<Case> {
    // A covariance with nothing between A and B, so that the least variance wants more of A
    // than its cap allows.
    let given = CovarianceConfig::matrix(&[
        vec![1.0e-4, 0.0, 1.5e-4],
        vec![0.0, 2.0e-4, 1.5e-4],
        vec![1.5e-4, 1.5e-4, 10.0e-4],
    ])
    .expect("the matrix is a covariance");

    let mut cases = Vec::new();
    for (second, way) in [(Second::Asset, "caps"), (Second::Group, "group")] {
        let bounds = || second.bounds(limits(second));
        let methods: Vec<(&str, Box<dyn Allocation>)> = vec![
            (
                "min_variance",
                Box::new(MinVariance::default().bounds(bounds())),
            ),
            (
                "min_variance/given_matrix",
                Box::new(
                    MinVariance::default()
                        .covariance(given.clone())
                        .bounds(bounds()),
                ),
            ),
            (
                "mean_variance",
                Box::new(MeanVariance::risk_aversion(10.0).bounds(bounds())),
            ),
            ("min_cvar", Box::new(MinCvar::default().bounds(bounds()))),
            ("min_mad", Box::new(MinMad::default().bounds(bounds()))),
            ("min_cdar", Box::new(MinCdar::default().bounds(bounds()))),
        ];
        for (name, method) in methods {
            cases.push(Case {
                name: format!("{way}/{name}"),
                second,
                method,
            });
        }
    }
    cases
}
