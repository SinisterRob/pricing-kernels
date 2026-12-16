//! Boundary and numerical controls for the pricing compiler audit.
use pricing_kernels::prelude::*;

#[test]
fn diagnostics_reject_ragged_columns_before_sorting() {
    let rows = [1.0; 2];
    for other in [&[1.0][..], &[1.0; 3]] {
        for [e, y, a, b] in [
            [other, &rows, &rows, &rows],
            [&rows, other, &rows, &rows],
            [&rows, &rows, other, &rows],
            [&rows, &rows, &rows, other],
        ] {
            assert!(matches!(
                double_lift_chart(e, y, a, b, 1),
                Err(PricingError::DimensionMismatch(_))
            ));
            if b.len() == rows.len() {
                assert!(matches!(
                    weighted_gini_index(e, y, a),
                    Err(PricingError::DimensionMismatch(_))
                ));
            }
        }
    }
}

#[test]
fn double_lift_preserves_tie_order_and_reserves_rows() {
    // Sorted exposures are 1, 2, 1, 96. The target alone would take all small risks.
    let chart = |n| {
        double_lift_chart(
            &[96., 1., 2., 1.],
            &[192., 4., 10., 8.],
            &[1., 2., 3., 4.],
            &[4., 1., 3., 4.],
            n,
        )
    };
    let buckets = chart(3).unwrap();
    assert_eq!(buckets.len(), 3);
    assert_eq!(buckets[0].exposure, 3.);
    assert_eq!(buckets[0].actual_pure_premium, 14. / 3.);
    assert_eq!(buckets[0].model_a_pure_premium, 8. / 3.);
    assert_eq!(buckets[0].model_b_pure_premium, 7. / 3.);
    assert_eq!(buckets[0].mean_ratio_b_to_a, 2.5 / 3.);
    assert_eq!(buckets[1].actual_pure_premium, 8.);
    assert_eq!(buckets[2].exposure, 96.);
    for n in 1..=4 {
        let rows = chart(n).unwrap();
        assert_eq!(rows.len(), n);
        assert_eq!(rows.iter().map(|b| b.exposure).sum::<f64>(), 100.);
        assert!(
            rows.iter()
                .enumerate()
                .all(|(i, b)| i == b.bucket && b.exposure > 0.)
        );
    }
    assert!(chart(usize::MAX).is_err());
}

#[test]
fn double_lift_cannot_report_zero_for_positive_predictions() {
    assert!(matches!(
        double_lift_chart(&[1e-200], &[0.], &[1e-200], &[1e-200], 1),
        Err(PricingError::OutOfBounds(_))
    ));
}

#[test]
fn gini_ties_are_permutation_invariant_even_with_large_exposure_gaps() {
    let large = 2_f64.powi(54);
    let gini = |e: &[f64]| weighted_gini_index(e, &[1.; 4], &[0., 0., 0., 1.]).unwrap();
    let result = gini(&[large, 2., 2., large]);
    assert_eq!(result, gini(&[2., 2., large, large]));
    assert_eq!(result.lorenz_curve.len(), 3);
    assert_eq!(result.lorenz_curve[2].cumulative_exposure, 1.);
}

#[test]
fn hachemeister_checks_both_panel_dimensions_and_keeps_group_order() {
    let t = &[-1., 0., 1.][..];
    let short = &[-1., 1.][..];
    let w = &[1.; 3][..];
    let times = &[t, short];
    let values = &[&[3., 5., 7.][..], &[6., 2.]];
    let weights = &[w, &[2.; 2]];
    let fit = hachemeister_credibility(times, values, weights).unwrap();
    assert_eq!(fit.epv, 0.);
    assert_eq!(fit.collective_beta, [4.5, 0.]);
    for (group, expected) in fit.groups.iter().zip([[5., 2.], [4., -2.]]) {
        assert_eq!(group.wls_beta, expected);
        assert_eq!(group.credibility_beta, expected);
    }
    for mismatched in [&[w][..], &[w, w], &[w, &[1.]]] {
        assert!(matches!(
            hachemeister_credibility(times, values, mismatched),
            Err(PricingError::DimensionMismatch(_))
        ));
        assert!(matches!(
            hachemeister_credibility(times, mismatched, weights),
            Err(PricingError::DimensionMismatch(_))
        ));
    }
}

#[test]
fn hachemeister_rejects_unrepresentable_covariance_even_with_exact_fits() {
    let times = &[-1., 0., 1.][..];
    let weights = &[1.; 3][..];
    let level = 2_f64.powi(600);
    assert!(matches!(
        hachemeister_credibility(&[times; 2], &[&[level; 3], &[-level; 3]], &[weights; 2]),
        Err(PricingError::OutOfBounds(_))
    ));
}

#[test]
fn bspline_handles_repeated_knots_zero_degree_and_extreme_spans() {
    let (_, steps) = bspline_basis(&[0., 1., 2.], &[0., 1., 1., 2.], 0).unwrap();
    assert_eq!(steps, [1., 0., 0., 0., 0., 1., 0., 0., 1.]);
    let m = f64::MAX;
    let (_, linear) = bspline_basis(&[-m, 0., m], &[-m, -m, m, m], 1).unwrap();
    assert_eq!(linear, [1., 0., 0.5, 0.5, 0., 1.]);
    let (_, inactive) = bspline_basis(&[1.], &[0., 0., 1e-320, 1., 1.], 1).unwrap();
    assert_eq!(inactive, [0., 0., 1.]);
}

#[test]
fn natural_spline_agrees_with_piecewise_polynomial_even_far_past_last_knot() {
    // On [0, 1] the last column is x^3/2, then x^3/2 - (x-1)^3 on [1, 2],
    // with a linear extension of slope 3 from (2, 3).
    let xs = [-1., 0.5, 1.5, 2., 3., 1e120];
    let (n, basis) = natural_cubic_spline_basis(&xs, &[0., 1., 2.]).unwrap();
    assert_eq!(n, 3);
    for ((row, x), expected) in basis
        .chunks_exact(n)
        .zip(xs)
        .zip([0., 0.0625, 1.5625, 3., 6., 3e120])
    {
        assert_eq!(row, [1., x, expected]);
    }
    assert!(matches!(
        natural_cubic_spline_basis(&[1e200], &[0., 1e200, 2e200]),
        Err(PricingError::OutOfBounds(_))
    ));
}

#[test]
fn exact_group_fits_keep_small_levels_when_the_collective_is_large() {
    let times = &[-1., 0., 1.][..];
    let weights = &[1.; 3][..];
    let fit = hachemeister_credibility(
        &[times; 2],
        &[&[1.; 3], &[2_f64.powi(60); 3]],
        &[weights; 2],
    )
    .unwrap();
    assert_eq!(fit.epv, 0.);
    assert_eq!(fit.groups[0].credibility_beta, [1., 0.]);
}

#[test]
fn cubic_bases_match_bernstein_and_truncated_power_forms() {
    let xs: Vec<_> = (0..=32).map(|i| f64::from(i) / 32.).collect();
    let (width, basis) = bspline_basis(&xs, &[0., 0., 0., 0., 1., 1., 1., 1.], 3).unwrap();
    assert_eq!(width, 4);
    for (row, &x) in basis.chunks_exact(width).zip(&xs) {
        let y = 1. - x;
        assert_eq!(row, [y * y * y, 3. * x * y * y, 3. * x * x * y, x * x * x]);
    }
    let knots = [-0.25, 0., 0.125, 0.5, 0.75];
    let (width, matrix) = natural_cubic_spline_basis(&xs, &knots).unwrap();
    for (row, &x) in matrix.chunks_exact(width).zip(&xs) {
        let d = |k: f64| ((x - k).max(0.).powi(3) - (x - 0.75).max(0.).powi(3)) / (0.75 - k);
        for (&value, &k) in row[2..].iter().zip(&knots) {
            assert!((value - (d(k) - d(0.5))).abs() < 1e-14);
        }
    }
}
