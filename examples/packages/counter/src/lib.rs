//! Minimal Rust library exported over the C ABI for `counter.sci`.

pub struct Counter {
    value: i64,
}

#[unsafe(no_mangle)]
pub extern "C" fn counter_new(start: i64) -> *mut Counter {
    Box::into_raw(Box::new(Counter { value: start }))
}

#[unsafe(no_mangle)]
pub extern "C" fn counter_add(c: *mut Counter, delta: i64) -> i64 {
    if c.is_null() {
        return 0;
    }
    let counter = unsafe { &mut *c };
    counter.value += delta;
    counter.value
}

#[unsafe(no_mangle)]
pub extern "C" fn counter_reset(c: *mut Counter) {
    if !c.is_null() {
        unsafe { (*c).value = 0 };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn counter_value(c: *const Counter) -> i64 {
    if c.is_null() {
        return 0;
    }
    unsafe { (*c).value }
}

#[unsafe(no_mangle)]
pub extern "C" fn counter_free(c: *mut Counter) {
    if !c.is_null() {
        unsafe {
            drop(Box::from_raw(c));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counter_lifecycle() {
        let c = counter_new(10);
        assert_eq!(counter_value(c), 10);
        assert_eq!(counter_add(c, 5), 15);
        counter_reset(c);
        assert_eq!(counter_value(c), 0);
        counter_free(c);
    }
}
