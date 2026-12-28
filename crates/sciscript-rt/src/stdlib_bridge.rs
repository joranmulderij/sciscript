//! Thin ABI bridge forwarding compiled SciScript calls into the pure-Rust
//! standard-library crates (`sciscript-linalg`, `sciscript-ode`, `sciscript-signal`, `sciscript-plot`).
//!
//! All actual algorithms live as safe, idiomatic Rust libraries in their own crates.

use crate::{str_from_raw, SciMat, SciVec};
use sciscript_ode::OdeSolution;
use sciscript_plot::Figure;
use sciscript_signal::Rng;

// ---- Linear Algebra (`sciscript-linalg`) ----

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_dot(a: *mut SciVec, b: *mut SciVec) -> f64 {
    let (sa, sb) = unsafe { ((*a).as_slice(), (*b).as_slice()) };
    sciscript_linalg::dot(sa, sb)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_vec_norm(a: *mut SciVec) -> f64 {
    sciscript_linalg::norm(unsafe { (*a).as_slice() })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_mat_transpose(m: *mut SciMat) -> *mut SciMat {
    let mat = unsafe { &*m };
    let out = sciscript_linalg::transpose(mat.rows, mat.cols, mat.as_slice());
    SciMat::from_col_major(mat.cols, mat.rows, out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_mat_mul_vec(m: *mut SciMat, v: *mut SciVec) -> *mut SciVec {
    let mat = unsafe { &*m };
    let vec = unsafe { (*v).as_slice() };
    SciVec::from_vec(sciscript_linalg::mat_mul_vec(
        mat.rows,
        mat.cols,
        mat.as_slice(),
        vec,
    ))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_mat_mul_mat(a: *mut SciMat, b: *mut SciMat) -> *mut SciMat {
    let (ma, mb) = unsafe { (&*a, &*b) };
    let out = sciscript_linalg::mat_mul_mat(
        ma.rows,
        ma.cols,
        ma.as_slice(),
        mb.rows,
        mb.cols,
        mb.as_slice(),
    );
    SciMat::from_col_major(ma.rows, mb.cols, out)
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_mat_solve(a: *mut SciMat, b: *mut SciVec) -> *mut SciVec {
    let (ma, vb) = unsafe { (&*a, (*b).as_slice()) };
    assert_eq!(ma.rows, ma.cols, "linear solve requires square matrix");
    let x = sciscript_linalg::solve_lu(ma.rows, ma.as_slice(), vb)
        .expect("linear solve failed");
    SciVec::from_vec(x)
}

// ---- ODE Integration (`sciscript-ode`) ----

/// Callback signature invoked by compiled SciScript ODE RHS wrappers.
pub type OdeRhsFn = extern "C" fn(t: f64, y: *mut SciVec, out_dy: *mut SciVec);

#[unsafe(no_mangle)]
pub extern "C" fn sci_ode_solve_rk45(
    rhs: OdeRhsFn,
    y0_ptr: *mut SciVec,
    t0: f64,
    t1: f64,
    rtol: f64,
    atol: f64,
) -> *mut OdeSolution {
    let y0 = unsafe { (*y0_ptr).as_slice() };
    let n = y0.len();
    let sol = sciscript_ode::solve_rk45(
        |t_eval, state| {
            let y_box = SciVec::from_vec(state.to_vec());
            let dy_box = SciVec::from_vec(vec![0.0; n]);
            rhs(t_eval, y_box, dy_box);
            let res = unsafe { (*dy_box).as_slice().to_vec() };
            unsafe {
                drop(Box::from_raw(y_box));
                drop(Box::from_raw(dy_box));
            }
            res
        },
        y0,
        t0,
        t1,
        rtol,
        atol,
    );
    Box::into_raw(Box::new(sol))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ode_sol_t(sol: *mut OdeSolution) -> *mut SciVec {
    let s = unsafe { &*sol };
    SciVec::from_vec(s.t.clone())
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_ode_sol_col(sol: *mut OdeSolution, col: i64) -> *mut SciVec {
    let s = unsafe { &*sol };
    let idx = col.max(0) as usize;
    assert!(idx < s.n_vars, "ODE state column {idx} out of bounds");
    SciVec::from_vec(s.cols[idx].clone())
}

// ---- Signal Processing, Statistics & RNG (`sciscript-signal`) ----

#[unsafe(no_mangle)]
pub extern "C" fn sci_fft_mag(v: *mut SciVec) -> *mut SciVec {
    SciVec::from_vec(sciscript_signal::fft_mag(unsafe { (*v).as_slice() }))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_stats_mean(v: *mut SciVec) -> f64 {
    sciscript_signal::mean(unsafe { (*v).as_slice() })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_stats_std(v: *mut SciVec) -> f64 {
    sciscript_signal::std_dev(unsafe { (*v).as_slice() })
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_rng_new(seed: i64) -> *mut Rng {
    Box::into_raw(Box::new(Rng::from_seed(seed)))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_rng_normal_vec(rng: *mut Rng, mean: f64, std: f64, n: i64) -> *mut SciVec {
    let r = unsafe { &mut *rng };
    SciVec::from_vec(r.normal_vec(mean, std, n.max(0) as usize))
}

// ---- Plotting (`sciscript-plot`) ----

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_new(title_ptr: *const u8, title_len: usize) -> *mut Figure {
    let title = unsafe { str_from_raw(title_ptr, title_len) };
    Box::into_raw(Box::new(Figure::new(title)))
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_xlabel(fig: *mut Figure, ptr: *const u8, len: usize) {
    let f = unsafe { &mut *fig };
    f.set_xlabel(unsafe { str_from_raw(ptr, len) });
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_ylabel(fig: *mut Figure, ptr: *const u8, len: usize) {
    let f = unsafe { &mut *fig };
    f.set_ylabel(unsafe { str_from_raw(ptr, len) });
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_line(
    fig: *mut Figure,
    x: *mut SciVec,
    y: *mut SciVec,
    label_ptr: *const u8,
    label_len: usize,
) {
    let f = unsafe { &mut *fig };
    let (sx, sy) = unsafe { ((*x).as_slice(), (*y).as_slice()) };
    f.add_line(sx, sy, unsafe { str_from_raw(label_ptr, label_len) });
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_scatter(
    fig: *mut Figure,
    x: *mut SciVec,
    y: *mut SciVec,
    label_ptr: *const u8,
    label_len: usize,
) {
    let f = unsafe { &mut *fig };
    let (sx, sy) = unsafe { ((*x).as_slice(), (*y).as_slice()) };
    f.add_scatter(sx, sy, unsafe { str_from_raw(label_ptr, label_len) });
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_size(fig: *mut Figure, width: i64, height: i64) {
    let f = unsafe { &mut *fig };
    f.set_size(width.max(0) as u32, height.max(0) as u32);
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_show(fig: *mut Figure, block: u8) -> i64 {
    let f = unsafe { &*fig };
    match f.show_with_block(block != 0) {
        Ok(_) => 0,
        Err(e) => {
            eprintln!("error: failed to show plot: {e}");
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_wait_all() {
    sciscript_plot::wait_for_open_plots();
}

#[unsafe(no_mangle)]
pub extern "C" fn sci_plot_save(fig: *mut Figure, path_ptr: *const u8, path_len: usize) -> i64 {
    let f = unsafe { &*fig };
    let path = unsafe { str_from_raw(path_ptr, path_len) };
    match f.save(path) {
        Ok(_) => 0,
        Err(e) => {
            eprintln!("error: failed to save plot `{path}`: {e}");
            -1
        }
    }
}

pub fn stdlib_jit_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        ("sci_vec_dot", sci_vec_dot as *const u8),
        ("sci_vec_norm", sci_vec_norm as *const u8),
        ("sci_mat_transpose", sci_mat_transpose as *const u8),
        ("sci_mat_mul_vec", sci_mat_mul_vec as *const u8),
        ("sci_mat_mul_mat", sci_mat_mul_mat as *const u8),
        ("sci_mat_solve", sci_mat_solve as *const u8),
        ("sci_ode_solve_rk45", sci_ode_solve_rk45 as *const u8),
        ("sci_ode_sol_t", sci_ode_sol_t as *const u8),
        ("sci_ode_sol_col", sci_ode_sol_col as *const u8),
        ("sci_fft_mag", sci_fft_mag as *const u8),
        ("sci_stats_mean", sci_stats_mean as *const u8),
        ("sci_stats_std", sci_stats_std as *const u8),
        ("sci_rng_new", sci_rng_new as *const u8),
        ("sci_rng_normal_vec", sci_rng_normal_vec as *const u8),
        ("sci_plot_new", sci_plot_new as *const u8),
        ("sci_plot_xlabel", sci_plot_xlabel as *const u8),
        ("sci_plot_ylabel", sci_plot_ylabel as *const u8),
        ("sci_plot_line", sci_plot_line as *const u8),
        ("sci_plot_scatter", sci_plot_scatter as *const u8),
        ("sci_plot_size", sci_plot_size as *const u8),
        ("sci_plot_show", sci_plot_show as *const u8),
        ("sci_plot_wait_all", sci_plot_wait_all as *const u8),
        ("sci_plot_save", sci_plot_save as *const u8),
    ]
}
