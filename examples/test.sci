use packages.counter
use packages.counter.Counter

fn main() {
    var counter = 0.1
    for i in 0..1000 {
        counter += 1
    }
    print(counter)
}
