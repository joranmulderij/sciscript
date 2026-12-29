use packages.counter
use fkj

fn main() {
    var a = [1.0]
    function(a)
    print(a)
}

fn function(mut a: Vec<float, 1>) {
    a[0] = 2.0
}
