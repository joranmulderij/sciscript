// Constrained nonlinear optimization (`std.optimization`) powered by pure-Rust SLSQP.

/// Objective function specification for nonlinear optimization (`min func(x)`).
pub struct Objective {
    /// Objective function returning the scalar value to minimize.
    pub func: fn(Vec<float, ?>) -> float
    /// Optional analytical gradient of `func`. When `None`, bound-respecting finite differences are used.
    pub grad: Option<fn(Vec<float, ?>) -> Vec<float, ?>> = None
}

impl Objective {
    /// Constructs an objective with an optional analytical gradient.
    pub fn new(
        func: fn(Vec<float, ?>) -> float,
        grad: Option<fn(Vec<float, ?>) -> Vec<float, ?>> = None,
    ) -> Self {
        Objective {
            func: func,
            grad: grad,
        }
    }
}

/// Constraint specification for constrained nonlinear optimization
/// (`g(x) <= 0` for inequality constraints, `h(x) == 0` for equality constraints).
pub struct Constraint {
    /// Constraint function returning a scalar residual (`<= 0` for inequality, `== 0` for equality).
    pub func: fn(Vec<float, ?>) -> float
    /// Optional analytical gradient of `func`. When `None`, bound-respecting finite differences are used.
    pub grad: Option<fn(Vec<float, ?>) -> Vec<float, ?>> = None
    /// Feasibility tolerance for this constraint.
    pub tol: float = 1e-8
}

impl Constraint {
    /// Constructs a constraint with optional analytical gradient and feasibility tolerance.
    pub fn new(
        func: fn(Vec<float, ?>) -> float,
        grad: Option<fn(Vec<float, ?>) -> Vec<float, ?>> = None,
        tol: float = 1e-8,
    ) -> Self {
        Constraint {
            func: func,
            grad: grad,
            tol: tol,
        }
    }
}

/// Bundled primal evaluation of a coupled optimization problem:
/// objective value `fun`, inequality constraint residuals `ineq` (`g(x) <= 0`),
/// and equality constraint residuals `eq` (`h(x) == 0`).
pub struct Eval {
    /// Objective value `f(x)` to minimize.
    pub fun: float
    /// Inequality constraint residuals `g(x) <= 0`.
    pub ineq: Vec<float, ?> = []
    /// Equality constraint residuals `h(x) == 0`.
    pub eq: Vec<float, ?> = []
}

/// Bundled first-order derivatives for a coupled optimization problem (`Eval`).
pub struct EvalGrad {
    /// Objective gradient `df/dx` (length `n`).
    pub grad: Vec<float, ?>
    /// Inequality constraint Jacobian (`m_ineq` rows, each of length `n`).
    pub ineq_jac: Vec<Vec<float, ?>, ?> = []
    /// Equality constraint Jacobian (`m_eq` rows, each of length `n`).
    pub eq_jac: Vec<Vec<float, ?>, ?> = []
}

/// Coupled optimization problem where a single `eval(x) -> Eval` computes the
/// objective and all constraint residuals together, reusing shared simulation work.
pub struct Problem {
    /// Joint primal evaluation function returning `Eval { fun, ineq, eq }`.
    pub eval: fn(Vec<float, ?>) -> Eval
    /// Optional analytical derivative callback returning `EvalGrad`.
    /// When `None`, bound-respecting finite differences of `eval` are used (also cached).
    pub grad: Option<fn(Vec<float, ?>) -> EvalGrad> = None
    /// Feasibility tolerance for inequality constraints (`g(x) <= ineq_tol`).
    pub ineq_tol: float = 1e-8
    /// Feasibility tolerance for equality constraints (`|h(x)| <= eq_tol`).
    pub eq_tol: float = 1e-8
}

impl Problem {
    /// Constructs a coupled problem with an optional analytical derivative callback.
    pub fn new(
        eval: fn(Vec<float, ?>) -> Eval,
        grad: Option<fn(Vec<float, ?>) -> EvalGrad> = None,
        ineq_tol: float = 1e-8,
        eq_tol: float = 1e-8,
    ) -> Self {
        Problem {
            eval: eval,
            grad: grad,
            ineq_tol: ineq_tol,
            eq_tol: eq_tol,
        }
    }
}

/// Configuration options for the SLSQP optimizer.
pub struct SlsqpOptions {
    /// Relative and absolute stopping tolerance on objective value change.
    pub ftol: float = 1e-6
    /// Relative and absolute stopping tolerance on design-variable step size.
    pub xtol: float = 1e-8
    /// Maximum number of solver evaluations (objective / line-search steps).
    pub max_iter: int = 200
    /// Base step size for bound-respecting finite-difference gradients when no analytical gradient is supplied.
    pub fd_step: float = 1e-7
}

/// Result returned by `optimization.slsqp`.
@drop("sci_opt_result_free")
pub extern type OptResult {
    /// Optimal design vector found by the solver.
    @get("sci_opt_res_x")
    pub x: Vec<float, ?>,
    /// Objective value evaluated at `x`.
    @get("sci_opt_res_fun")
    pub fun: float,
    /// `true` if the solver converged to a feasible solution within tolerance.
    @get("sci_opt_res_success")
    pub success: bool,
    /// Number of major SQP iterations (gradient evaluations) performed.
    @get("sci_opt_res_iterations")
    pub iterations: int,
    /// Total number of objective function evaluations (including finite differences).
    @get("sci_opt_res_nfev")
    pub nfev: int,
    /// Human-readable termination status message.
    @get("sci_opt_res_message")
    pub message: str,
}

extern "C" fn sci_opt_slsqp(
    objective: fn(Vec<float, ?>) -> float,
    x0: Vec<float, ?>,
    grad: Option<fn(Vec<float, ?>) -> Vec<float, ?>>,
    bounds: Vec<(float, float), ?>,
    ineq: Vec<Constraint, ?>,
    eq: Vec<Constraint, ?>,
    ftol: float,
    xtol: float,
    max_iter: int,
    fd_step: float,
) -> OptResult

/// Minimizes `objective.func(x)` starting from `x0` using Sequential Least Squares Programming (SLSQP),
/// subject to optional box `bounds` (`(lower, upper)` per variable), inequality constraints
/// `g(x) <= 0` (`ineq`), and equality constraints `h(x) == 0` (`eq`).
pub fn slsqp(
    objective: Objective,
    x0: Vec<float, ?>,
    bounds: Vec<(float, float), ?> = [],
    ineq: Vec<Constraint, ?> = [],
    eq: Vec<Constraint, ?> = [],
    options: SlsqpOptions = SlsqpOptions {},
) -> OptResult {
    sci_opt_slsqp(
        objective.func,
        x0,
        objective.grad,
        bounds,
        ineq,
        eq,
        options.ftol,
        options.xtol,
        options.max_iter,
        options.fd_step,
    )
}

extern "C" fn sci_opt_slsqp_problem(
    eval: fn(Vec<float, ?>) -> Eval,
    x0: Vec<float, ?>,
    grad: Option<fn(Vec<float, ?>) -> EvalGrad>,
    bounds: Vec<(float, float), ?>,
    ineq_tol: float,
    eq_tol: float,
    ftol: float,
    xtol: float,
    max_iter: int,
    fd_step: float,
) -> OptResult

/// Minimizes a coupled `Problem` starting from `x0` using Sequential Least Squares
/// Programming (SLSQP), evaluating `problem.eval(x)` at most once per unique `x`
/// and reusing its result across the objective and all inequality/equality constraints.
pub fn slsqp_problem(
    problem: Problem,
    x0: Vec<float, ?>,
    bounds: Vec<(float, float), ?> = [],
    options: SlsqpOptions = SlsqpOptions {},
) -> OptResult {
    sci_opt_slsqp_problem(
        problem.eval,
        x0,
        problem.grad,
        bounds,
        problem.ineq_tol,
        problem.eq_tol,
        options.ftol,
        options.xtol,
        options.max_iter,
        options.fd_step,
    )
}
