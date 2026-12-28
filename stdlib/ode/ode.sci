// Ordinary differential equation solvers (`ode.solve`) using adaptive Dormand-Prince RK45 integration.

/// Adaptive RK45 ODE integration result containing time points `t` and state columns `y`.
@drop("sci_ode_sol_free")
pub extern type OdeSolution {
    /// Adaptive solver time grid `t` in seconds.
    @get("sci_ode_sol_t")
    pub t: Vec<float[s], ?>,
    /// State trajectory columns `y[i]` (one vector per state component).
    @index_get("sci_ode_sol_col")
    pub y: Vec<Vec<float, ?>, ?>,
}

extern "C" fn sci_ode_solve_rk45<const N: int>(
    rhs: fn(float[s], Vec<float, N>) -> Vec<float, N>,
    y0: Vec<float, N>,
    t0: float[s],
    t1: float[s],
    rtol: float,
    atol: float,
) -> OdeSolution

/// Solves an initial-value ODE system `dy/dt = rhs(t, y)` over `t_span` using adaptive Dormand-Prince RK45 integration.
pub fn solve<const N: int>(
    rhs: fn(float[s], Vec<float, N>) -> Vec<float, N>,
    y0: Vec<float, N>,
    t_span: (float[s], float[s]),
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> OdeSolution {
    let (t0, t1) = t_span
    sci_ode_solve_rk45(rhs, y0, t0, t1, rtol, atol)
}
