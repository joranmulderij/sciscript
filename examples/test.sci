use packages.counter
use packages.counter.Counter

enum A<Type> {
    A(a: Type)
}

trait Trait {
    fn must_have(self) -> int
}

impl Trait for A<int> {
    fn must_have(self) -> int {
        match self {
            A(a) => a
        }
    }
}

fn main() {
    let a = A.A(3)
    print(test(a))
}

fn test<T: Trait>(a: T) -> int {
    return a.must_have()
}
