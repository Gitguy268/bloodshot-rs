//! Keyframes, easing and springs. Every value is a pure function of time.

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Ease {
    Linear,
    Hold,
    Smooth,
    Bezier([f64; 4]),
    /// Period in seconds and bounce. Needs the frame rate, so the period is stored in frames.
    Spring(f64, f64),
}

#[derive(Clone, PartialEq, Debug)]
pub struct Key {
    pub at: f64,
    pub v: Vec<f64>,
    pub ease: Ease,
}

/// A constant is a track with one key. Never empty.
#[derive(Clone, PartialEq, Debug)]
pub struct Track(pub Vec<Key>);

fn bezier([x1, y1, x2, y2]: [f64; 4], x: f64) -> f64 {
    let at = |a: f64, b: f64, t: f64| {
        let s = 1.0 - t;
        3.0 * s * s * t * a + 3.0 * s * t * t * b + t * t * t
    };
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..40 {
        let mid = (lo + hi) * 0.5;
        if at(x1, x2, mid) < x { lo = mid } else { hi = mid }
    }
    at(y1, y2, (lo + hi) * 0.5)
}

/// Step response of a damped spring: frequency 2 pi / period, damping ratio 1 - bounce.
fn spring(t: f64, period: f64, bounce: f64) -> f64 {
    let w = std::f64::consts::TAU / period;
    let z = 1.0 - bounce;
    if z >= 1.0 {
        return 1.0 - (1.0 + w * t) * (-w * t).exp();
    }
    let d = w * (1.0 - z * z).sqrt();
    1.0 - (-z * w * t).exp() * ((d * t).cos() + z * w / d * (d * t).sin())
}

impl Ease {
    fn at(self, u: f64, span: f64) -> f64 {
        match self {
            Ease::Linear => u,
            Ease::Hold => 0.0,
            Ease::Smooth => u * u * (3.0 - 2.0 * u),
            Ease::Bezier(p) => bezier(p, u),
            Ease::Spring(period, bounce) => spring(u * span, period, bounce),
        }
    }
}

impl Track {
    pub fn constant(v: Vec<f64>) -> Self {
        Track(vec![Key { at: 0.0, v, ease: Ease::Linear }])
    }

    pub fn is_static(&self) -> bool {
        self.0.len() == 1
    }

    /// Whether the value changes anywhere between two times.
    pub fn moves(&self, from: f64, to: f64) -> bool {
        let (from, to) = (from.min(to), from.max(to));
        self.0.windows(2).any(|k| k[0].v != k[1].v && k[0].at < to && k[1].at > from && (k[0].ease != Ease::Hold || k[1].at <= to))
    }

    pub fn at(&self, t: f64, i: usize) -> f64 {
        let k = &self.0;
        let n = k.partition_point(|k| k.at <= t);
        if n == 0 {
            return k[0].v[i];
        }
        let a = &k[n - 1];
        let Some(b) = k.get(n) else { return a.v[i] };
        let span = b.at - a.at;
        a.v[i] + (b.v[i] - a.v[i]) * a.ease.at((t - a.at) / span, span)
    }

    /// Integral from 0 to t. Exact for linear and hold keys, which is all a speed ramp accepts.
    pub fn integral(&self, t: f64) -> f64 {
        if t < 0.0 {
            return self.0[0].v[0] * t;
        }
        let mut cuts: Vec<f64> = self.0.iter().map(|k| k.at).filter(|&a| a > 0.0 && a < t).collect();
        cuts.push(t);
        let (mut from, mut sum) = (0.0, 0.0);
        for to in cuts {
            sum += self.at((from + to) * 0.5, 0) * (to - from);
            from = to;
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(ease: Ease) -> Track {
        Track(vec![Key { at: 0.0, v: vec![0.0], ease }, Key { at: 20.0, v: vec![100.0], ease: Ease::Linear }])
    }

    #[test]
    fn easing_hits_both_ends_and_holds() {
        for e in [Ease::Linear, Ease::Smooth, Ease::Bezier([0.16, 1.0, 0.3, 1.0])] {
            let t = track(e);
            assert!((t.at(0.0, 0)).abs() < 1e-6 && (t.at(20.0, 0) - 100.0).abs() < 1e-6);
            assert_eq!(t.at(-5.0, 0), 0.0);
            assert_eq!(t.at(99.0, 0), 100.0);
        }
        assert_eq!(track(Ease::Hold).at(19.9, 0), 0.0);
        assert!((track(Ease::Bezier([0.25, 0.25, 0.75, 0.75])).at(5.0, 0) - 25.0).abs() < 1e-6);
    }

    #[test]
    fn spring_overshoots_only_with_bounce() {
        let peak = |b| (0..200).map(|i| spring(i as f64 * 0.1, 10.0, b)).fold(0.0, f64::max);
        assert!(peak(0.0) <= 1.0);
        // Damping ratio 0.38 overshoots by exp(-pi z / sqrt(1 - z^2)) = 27.5%.
        assert!((peak(0.62) - 1.275).abs() < 0.002, "{}", peak(0.62));
    }

    #[test]
    fn speed_ramp_integrates() {
        let t = Track(vec![
            Key { at: 0.0, v: vec![1.0], ease: Ease::Linear },
            Key { at: 10.0, v: vec![3.0], ease: Ease::Hold },
            Key { at: 20.0, v: vec![0.0], ease: Ease::Linear },
        ]);
        assert!((t.integral(10.0) - 20.0).abs() < 1e-9);
        assert!((t.integral(25.0) - 50.0).abs() < 1e-9);
    }
}
