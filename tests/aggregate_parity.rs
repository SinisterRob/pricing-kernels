//! Independent compound-law checks through the public pricing API.
use pricing_kernels::prelude::*;

#[test]
fn underflowing_seeds_recover_count_laws() {
    for (freq, mean, variance, ratio) in [
        (
            FrequencyDistribution::Poisson { lambda: 1000.0 },
            1000.0,
            1000.0,
            1000.0 / 1001.0,
        ),
        (
            FrequencyDistribution::NegativeBinomial {
                r: 1200.0,
                beta: 1.0,
            },
            1200.0,
            2400.0,
            1200.0 / 1201.0,
        ),
    ] {
        let dist = panjer_recursion(freq, &[0.0, 1.0], 1.0, 2048).unwrap();
        let mode = mean as usize;
        assert!((dist.total_mass() - 1.0).abs() < 1e-11);
        assert!((dist.pmf()[mode + 1] / dist.pmf()[mode] - ratio).abs() < 1e-12);
        let centered: f64 = dist
            .pmf()
            .iter()
            .enumerate()
            .map(|(i, p)| p * (i as f64 - mean).powi(2))
            .sum();
        assert!((centered - variance).abs() < 1e-7);
    }
}

#[test]
fn preserves_pricing_grid_and_tilt_conventions() {
    let freq = FrequencyDistribution::Poisson { lambda: 2.0 };
    let one = panjer_recursion(freq, &[1.0 - 5e-7], 1.0, 1).unwrap();
    assert_eq!(one.pmf(), &[1.0]);
    assert!(panjer_recursion(freq, &[0.0, 1.0], 1.0, 1).is_err());
    let fft = |tilt| fft_aggregate_loss(freq, &[0.5, 0.5], 1.0, 64, tilt).unwrap();
    assert_eq!(fft(None).pmf(), fft(Some(0.0)).pmf());
    // Thinning Poisson(2) by 1/2 gives Poisson(1).
    for dist in [
        fft(None),
        fft(Some(14.0 / 64.0)),
        panjer_recursion(freq, &[0.499_999_9; 2], 1.0, 64).unwrap(),
    ] {
        let mut p = (-1.0_f64).exp();
        for (i, &mass) in dist.pmf().iter().enumerate() {
            assert!((p - mass).abs() < 1e-11);
            p /= (i + 1) as f64;
        }
    }
}

#[test]
fn scaling_work_is_bounded_independently_of_the_grid_limit() {
    let freq = FrequencyDistribution::Poisson { lambda: 1000.0 };
    assert!(matches!(
        panjer_recursion(freq, &[0.0, 1.0], 1.0, 16_384),
        Err(PricingError::OutOfBounds(msg)) if msg.contains("fft_aggregate_loss")
    ));
    // A normal seed still uses direct recursion on larger grids.
    let direct = FrequencyDistribution::Poisson { lambda: 400.0 };
    let dist = panjer_recursion(direct, &[0.0, 1.0], 1.0, 16_384).unwrap();
    assert!((dist.total_mass() - 1.0).abs() < 1e-10);
}
