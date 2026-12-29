use packages.counter
use fkj

struct A {
    pub a: float
    pub b: float = 2
}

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
}

fn function(mut a: Vec<float, 1>) {
    a[0] = 2.0
}
