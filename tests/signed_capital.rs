//! Integer arithmetic keeps the signed oracle exact until the final division.
use pricing_kernels::prelude::*;

fn close(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-12 * want.abs().max(1.0),
        "{got} vs {want}"
    );
}

#[test]
fn signed_euler_agrees_with_exact_order_statistic_weights() {
    // Six outcomes, including tied totals with different line compositions.
    // The probability axis has 12 ticks. Split each tie block evenly.
    let rows = [
        [-9_i128, 5, 11, -7, 8, 2],
        [4, -2, -8, 9, 1, 7],
        [1, 0, 0, 1, -2, 0],
    ];
    let values = rows.map(|row| row.map(|x| x as f64));
    let lines = values.each_ref().map(<[_; 6]>::as_slice);
    let totals: [i128; 6] = std::array::from_fn(|i| rows.iter().map(|r| r[i]).sum());
    let samples = totals.map(|x| x as f64);
    for lo in 0_usize..12 {
        for hi in lo + 1..=12 {
            let band = |order: &[i128; 6], cash: &[i128; 6]| {
                let mut numerator = 0_i128;
                for (i, x) in order.iter().enumerate() {
                    let start = 2 * order.iter().filter(|v| *v < x).count();
                    let tied = order.iter().filter(|v| *v == x).count();
                    let ticks = hi.min(start + 2 * tied).saturating_sub(lo.max(start));
                    // 60 is divisible by every possible tie size.
                    numerator += cash[i] * (ticks * (60 / tied)) as i128;
                }
                numerator as f64 / (60 * (hi - lo)) as f64
            };
            let low = lo as f64 / 12.0;
            let high = hi as f64 / 12.0;
            let r = euler_rvar_allocation(&lines, low, high).unwrap();
            let risk = band(&totals, &totals);
            close(r.portfolio_risk_measure, risk);
            close(sample_rvar(&samples, low, high).unwrap(), risk);
            close(r.allocated_total.iter().sum(), risk);
            for (i, row) in rows.iter().enumerate() {
                close(r.allocated_total[i], band(&totals, row));
                close(r.standalone_risk_measures[i], band(row, row));
                close(
                    r.allocated_capital[i],
                    band(&totals, row) - row.iter().sum::<i128>() as f64 / 6.0,
                );
            }
            if hi == 12 && lo > 0 {
                let tvar = euler_tvar_allocation(&lines, low).unwrap();
                close(tvar.portfolio_risk_measure, risk);
                for (i, row) in rows.iter().enumerate() {
                    close(tvar.allocated_total[i], band(&totals, row));
                }
            }
        }
    }
}

#[test]
fn adjacent_probability_bands_choose_the_correct_cell() {
    for n in 2..=32 {
        let values: Vec<_> = (0..n).map(|i| i as f64 - 5.0).collect();
        for k in 1..n {
            let p = k as f64 / n as f64;
            let (lo, hi) = (p.next_down(), p.next_up());
            // At powers of two the two adjacent floating-point gaps differ.
            let expected = values[k - 1] + (hi - p) / (hi - lo);
            let crossing = euler_rvar_allocation(&[&values], lo, hi).unwrap();
            close(crossing.portfolio_risk_measure, expected);
            close(crossing.allocated_total[0], expected);
            close(crossing.standalone_risk_measures[0], expected);
            close(sample_rvar(&values, lo, hi).unwrap(), expected);
            for (lo, hi, idx) in [(p.next_down(), p, k - 1), (p, p.next_up(), k)] {
                let r = euler_rvar_allocation(&[&values], lo, hi).unwrap();
                assert_eq!(sample_rvar(&values, lo, hi).unwrap(), values[idx]);
                assert_eq!(r.portfolio_risk_measure, values[idx], "n={n}, [{lo}, {hi}]");
                assert_eq!(r.standalone_risk_measures, [values[idx]]);
                assert_eq!(r.allocated_total, [values[idx]]);
            }
        }
    }
}

#[test]
fn signed_mean_retains_small_terms() {
    for values in [[1e16, 1.0, -1e16], [-1e16, 1.0, 1e16]] {
        close(sample_rvar(&values, 0.0, 1.0).unwrap(), 1.0 / 3.0);
        let r = euler_rvar_allocation(&[&values], 0.0, 1.0).unwrap();
        close(r.portfolio_mean, 1.0 / 3.0);
        close(r.portfolio_risk_measure, 1.0 / 3.0);
        close(r.standalone_risk_measures[0], 1.0 / 3.0);
    }
}

#[test]
fn signed_totals_are_invariant_under_all_line_permutations() {
    let rows = [
        [10_000_000_000_000_000_i128; 2],
        [1, 0],
        [-10_000_000_000_000_000; 2],
    ];
    for perm in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let matrix = ScenarioMatrix::try_new(
            perm.map(|i| i.to_string()).to_vec(),
            perm.iter()
                .map(|&i| rows[i].map(|x| x as f64).to_vec())
                .collect(),
        )
        .unwrap();
        assert_eq!(matrix.portfolio_totals(), [1.0, 0.0]);
        let amounts = perm.map(|i| rows[i].map(|x| x as f64));
        let rmk = rmk_risk_adjusted_pricing(
            &amounts.each_ref().map(<[_; 2]>::as_slice),
            DistortionOperator::Tvar { alpha: 0.5 },
        )
        .unwrap();
        close(rmk.portfolio_expected_loss, 0.5);
        close(rmk.portfolio_price, 1.0);
        let tvar = matrix.euler_tvar(0.5).unwrap();
        close(tvar.portfolio_mean, 0.5);
        close(tvar.portfolio_risk_measure, 1.0);
        close(matrix.euler_sd(2.0).unwrap().portfolio_risk_measure, 1.5);
        close(matrix.myers_read(0.75).unwrap().default_put_value, 0.125);
        for (i, j) in perm.into_iter().enumerate() {
            close(tvar.allocated_total[i], rows[j][0] as f64);
        }
    }
}

#[test]
fn totals_retry_overflowing_partial_sums() {
    let m = ScenarioMatrix::try_new(
        vec!["a".into(), "b".into(), "c".into()],
        vec![vec![1e308], vec![1e308], vec![-1e308]],
    )
    .unwrap();
    assert_eq!(m.portfolio_totals(), [1e308]);
}

#[test]
fn myers_read_rejects_material_cancellation_in_scenario_means() {
    // Exact portfolio liability is 1/2. A plain running sum gives 1/4.
    let result = myers_read_allocation(&[&[1e16, 1.0, -1e16, 1.0]], 2.0);
    match result {
        Ok(fit) => close(fit.portfolio_liability, 0.5),
        Err(PricingError::OutOfBounds(msg)) => assert!(msg.contains("cancellation")),
        Err(other) => panic!("{other}"),
    }
}
