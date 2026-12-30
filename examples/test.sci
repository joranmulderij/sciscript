use packages.counter
use packages.counter.Counter

enum A {
    A
}

trait Trait {
    fn must_have(self) -> int
}

impl Trait for A {
    fn must_have(self) -> int { 12 }
}

fn main() {
    let a = A.A
    print(test(a))
}

fn test<T: Trait>(a: T) -> int {
    return a.must_have()
}
