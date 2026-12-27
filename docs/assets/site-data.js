// Navigation and search index for SciScript documentation
window.SCISCRIPT_DOCS = {
  version: "Spec v0.1",
  nav: [
    {
      section: "Getting Started",
      items: [
        { title: "Introduction & Overview", href: "index.html", desc: "Design goals, core philosophy, and quick tour of SciScript." },
        { title: "Language Tour", href: "tour.html", desc: "End-to-end walkthrough: variables, units, matrices, ODEs, and plotting." }
      ]
    },
    {
      section: "Language Specification",
      items: [
        { title: "Lexical & Syntax Grammar", href: "syntax.html", desc: "Brace-delimited blocks, literals, operators, expressions, and formal EBNF grammar." },
        { title: "Type System", href: "types.html", desc: "Static typing, Hindley-Milner inference, structs, enums, traits, generics, and value semantics." },
        { title: "Physical Units & Dimensions", href: "units.html", desc: "First-class compile-time dimensional analysis, SI units, custom dimensions, and conversions." },
        { title: "Tensors, Matrices & Indexing", href: "tensors.html", desc: "Shape-checked vectors, matrices, tensors, slicing, broadcasting, and Einstein summation." },
        { title: "Functions, Control Flow & Modules", href: "control-flow.html", desc: "Functions, pipes, pattern matching, loops, comprehensions, modules, and sci.toml packages." }
      ]
    },
    {
      section: "Scientific & Modeling Features",
      items: [
        { title: "Autodiff & ODE Integration", href: "modeling.html", desc: "Compiler-native forward-mode automatic differentiation (deriv/jvp/grad/jacobian), @custom_jvp, and std.ode integration." }
      ]
    },
    {
      section: "Standard Library Modules",
      items: [
        { title: "std.plot — Visualization", href: "stdlib-plot.html", desc: "2D/3D plots, subplots, vector fields, animations, themes, and SVG/PNG/PDF/TikZ export." },
        { title: "std.linalg & std.math", href: "stdlib-math.html", desc: "Elementary & special functions, complex arithmetic, decompositions, and sparse linear solvers." },
        { title: "std.solve, std.signal & std.stats", href: "stdlib-science.html", desc: "ODE/DAE solvers, optimization, root finding, FFT/filtering, statistics, and Monte Carlo." },
        { title: "std.io & std.data", href: "stdlib-data.html", desc: "Typed tables, CSV, Parquet, HDF5, NetCDF, JSON, and C/Fortran FFI." }
      ]
    },
    {
      section: "Examples & Architecture",
      items: [
        { title: "Engineering Examples", href: "examples.html", desc: "Complete models: RLC circuit, 2D heat equation, orbital mechanics, and PID control." },
        { title: "Compiler Architecture", href: "compiler-link.html", desc: "Overview and links to the Rust native compiler specification in /implementation." }
      ]
    }
  ]
};
