//! Small deterministic byte-stream generator and same-failure shrinker.
//! Properties return a stable failure name. Domain adapters must be total.
pub struct Gen(pub u64);
impl Gen {
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
}
pub type Check = Result<(), &'static str>;
pub fn shrink(mut x: Vec<u8>, bad: impl Fn(&[u8]) -> bool) -> Vec<u8> {
    let mut chunk = x.len();
    while chunk > 0 {
        let mut start = 0;
        while start + chunk <= x.len() {
            let mut y = x.clone();
            y.drain(start..start + chunk);
            if bad(&y) {
                x = y
            } else {
                start += 1
            }
        }
        chunk /= 2;
    }
    for i in 0..x.len() {
        for v in 0..x[i] {
            let mut y = x.clone();
            y[i] = v;
            if bad(&y) {
                x = y;
                break;
            }
        }
    }
    x
}
pub fn check(name: &str, seed: u64, n: usize, max: usize, property: impl Fn(&[u8]) -> Check) {
    let mut rng = Gen(seed);
    for i in 0..n {
        let len = rng.next() as usize % (max + 1);
        let x: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        if let Err(why) = property(&x) {
            let y = shrink(x, |z| property(z) == Err(why));
            panic!("{name} {why} seed={seed} case={i} shrunk={y:?}");
        }
    }
    println!("{name}: passed {n} seed={seed} max_bytes={max}");
}
