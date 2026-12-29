use packages.counter
use packages.counter.Counter

struct A {
    pub a: float
    pub b: float = 2
}

enum En {
    A(f: int)
}

type State = (float[m], float[m/s])

fn main() {
    var a = [1.0]
    function(a)
    print(a)

    let c = counter.Counter.new()
    c.increment()
    print(c.value)
    print(c)

    let a = A { a: 2 }
    print(a)

    let e = En.A(2)
    print(e)
}

fn function(mut a: Vec<float, 1>) {
    a[0] = 2.0
}
