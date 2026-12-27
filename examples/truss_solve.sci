// 3-Node Spring Truss — Matrix Linear Solve (`K \ f`) with Compile-Time SI Units

fn main() {
    let K = [
         200.0, -100.0,    0.0;
        -100.0,  200.0, -100.0;
           0.0, -100.0,  100.0
    ] [N/m]

    let f = [0.0, 50.0, 100.0] [N]

    // Solve K * u = f natively via LU factorization with partial pivoting
    let u = K \ f
    let energy = 0.5 * dot(f, u)

    print("Nodal displacements [m]:  ${u}")
    print("Nodal displacements [mm]: ${u in [mm]}")
    print("Total strain energy:      ${energy:.2f} J")
}
