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

/// Bundled evaluation of a coupled optimization problem:
/// objective value `fun`, inequality constraint residuals `ineq` (`g(x) <= 0`),
/// equality constraint residuals `eq` (`h(x) == 0`), and optional analytical
/// gradients/Jacobians (`grad`, `ineq_jac`, `eq_jac`).
/// Any derivative left as `None` falls back to cached bound-respecting finite differences.
pub struct Eval {
    /// Objective value `f(x)` to minimize.
    pub fun: float
    /// Optional analytical objective gradient `df/dx` (length `n`).
    pub grad: Option<Vec<float, ?>> = None
    /// Inequality constraint residuals `g(x) <= 0`.
    pub ineq: Vec<float, ?> = []
    /// Optional analytical inequality constraint Jacobian (`m_ineq` rows, each of length `n`).
    pub ineq_jac: Option<Vec<Vec<float, ?>, ?>> = None
    /// Equality constraint residuals `h(x) == 0`.
    pub eq: Vec<float, ?> = []
    /// Optional analytical equality constraint Jacobian (`m_eq` rows, each of length `n`).
    pub eq_jac: Option<Vec<Vec<float, ?>, ?>> = None
}

/// Coupled optimization problem where a single `eval(x) -> Eval` computes the
/// objective, constraint residuals, and (optionally) analytical derivatives together,
/// reusing shared simulation work across all outputs.
pub struct Problem {
    /// Joint evaluation function returning `Eval`.
    pub eval: fn(Vec<float, ?>) -> Eval
    /// Feasibility tolerance for inequality constraints (`g(x) <= ineq_tol`).
    pub ineq_tol: float = 1e-8
    /// Feasibility tolerance for equality constraints (`|h(x)| <= eq_tol`).
    pub eq_tol: float = 1e-8
}

impl Problem {
    /// Constructs a coupled optimization problem from a joint `eval(x) -> Eval` function.
    pub fn new(
        eval: fn(Vec<float, ?>) -> Eval,
        ineq_tol: float = 1e-8,
        eq_tol: float = 1e-8,
    ) -> Self {
        Problem {
            eval: eval,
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
/// and reusing its values and gradients across the objective and all constraints.
pub fn slsqp_problem(
    problem: Problem,
    x0: Vec<float, ?>,
    bounds: Vec<(float, float), ?> = [],
    options: SlsqpOptions = SlsqpOptions {},
) -> OptResult {
    sci_opt_slsqp_problem(
        problem.eval,
        x0,
        bounds,
        problem.ineq_tol,
        problem.eq_tol,
        options.ftol,
        options.xtol,
        options.max_iter,
        options.fd_step,
    )
}

/// Configuration options for `optimization.check_gradients`.
pub struct GradCheckOptions {
    /// Base step size for bound-respecting finite differences (`h_i = fd_step * (1 + |x_i|)`).
    pub fd_step: float = 1e-6
    /// Absolute error tolerance in `|analytical - fd| <= atol + rtol * max(|analytical|, |fd|)`.
    pub atol: float = 1e-5
    /// Relative error tolerance in `|analytical - fd| <= atol + rtol * max(|analytical|, |fd|)`.
    pub rtol: float = 1e-4
}

/// Result returned by `optimization.check_gradients`.
@drop("sci_opt_grad_check_free")
pub extern type GradCheckResult {
    /// `true` if every checked analytical derivative matches finite differences within tolerance.
    @get("sci_opt_gc_passed")
    pub passed: bool,
    /// Maximum absolute error `|analytical - fd|` across all checked entries.
    @get("sci_opt_gc_max_abs_err")
    pub max_abs_err: float,
    /// Maximum relative error `|analytical - fd| / max(|analytical|, |fd|, 1e-12)` across all checked entries.
    @get("sci_opt_gc_max_rel_err")
    pub max_rel_err: float,
    /// Analytical objective gradient `df/dx` (empty if `Eval.grad` was `None`).
    @get("sci_opt_gc_grad_analytical")
    pub grad_analytical: Vec<float, ?>,
    /// Finite-difference objective gradient `df/dx` (empty if `Eval.grad` was `None`).
    @get("sci_opt_gc_grad_fd")
    pub grad_fd: Vec<float, ?>,
    /// Analytical inequality constraint Jacobian (`m_ineq` rows; empty if `Eval.ineq_jac` was `None`).
    @get("sci_opt_gc_ineq_jac_analytical")
    pub ineq_jac_analytical: Vec<Vec<float, ?>, ?>,
    /// Finite-difference inequality constraint Jacobian (`m_ineq` rows; empty if `Eval.ineq_jac` was `None`).
    @get("sci_opt_gc_ineq_jac_fd")
    pub ineq_jac_fd: Vec<Vec<float, ?>, ?>,
    /// Analytical equality constraint Jacobian (`m_eq` rows; empty if `Eval.eq_jac` was `None`).
    @get("sci_opt_gc_eq_jac_analytical")
    pub eq_jac_analytical: Vec<Vec<float, ?>, ?>,
    /// Finite-difference equality constraint Jacobian (`m_eq` rows; empty if `Eval.eq_jac` was `None`).
    @get("sci_opt_gc_eq_jac_fd")
    pub eq_jac_fd: Vec<Vec<float, ?>, ?>,
    /// Total number of `problem.eval` evaluations performed.
    @get("sci_opt_gc_nfev")
    pub nfev: int,
    /// Human-readable summary or failure diagnostic.
    @get("sci_opt_gc_message")
    pub message: str,
}

extern "C" fn sci_opt_check_gradients(
    eval: fn(Vec<float, ?>) -> Eval,
    x: Vec<float, ?>,
    bounds: Vec<(float, float), ?>,
    fd_step: float,
    atol: float,
    rtol: float,
) -> GradCheckResult

/// Verifies analytical derivatives (`grad`, `ineq_jac`, `eq_jac`) returned by `problem.eval(x)`
/// against bound-respecting finite differences at `x`.
pub fn check_gradients(
    problem: Problem,
    x: Vec<float, ?>,
    bounds: Vec<(float, float), ?> = [],
    options: GradCheckOptions = GradCheckOptions {},
) -> GradCheckResult {
    sci_opt_check_gradients(
        problem.eval,
        x,
        bounds,
        options.fd_step,
        options.atol,
        options.rtol,
    )
}
