use pricing_kernels::trending::{
    MyersCohnSpec, loss_ratio_indication, myers_cohn_profit_load, pure_premium_indication,
    roe_implied_profit_load, solve_capped_rate_off_balance,
};

#[test]
fn golden_werner_modlin_ch8_pp_and_lr_equivalence() {
    let pp = pure_premium_indication(450.0, 45.0, 0.15, 0.05, 580.0).expect("pp");
    assert!((pp.permissible_loss_ratio - 0.80).abs() < 1e-12);
    assert!((pp.indicated_rate - 618.75).abs() < 1e-12);
    assert!((pp.indicated_change - 0.066_810_344_827_586_2).abs() < 1e-12);

    let lr = loss_ratio_indication(450.0 / 580.0, 45.0 / 580.0, 0.15, 0.05).expect("lr");
    assert!((lr.indicated_change - pp.indicated_change).abs() < 1e-12);
}

#[test]
fn golden_roe_implied_profit_load() {
    let res = roe_implied_profit_load(0.12, 0.05, 0.21, 0.50, 1.20).expect("roe");
    assert!((res.after_tax_yield - 0.0395).abs() < 1e-12);
    assert!((res.profit_provision - (-0.009_050_632_911_392_406)).abs() < 1e-10);
}

#[test]
fn golden_myers_cohn_1_period_exact() {
    let spec = MyersCohnSpec {
        expected_losses: 100.0,
        loss_payout_pattern: vec![1.0],
        expected_expenses: 0.0,
        pv_expenses: None,
        surplus_schedule: vec![50.0],
        risk_free_rate: 0.06,
        loss_discount_rate: 0.04,
        tax_rate: 0.34,
        uw_tax_time: 1.0,
    };
    let res = myers_cohn_profit_load(&spec).expect("myers-cohn");
    assert!((res.pv_losses - 100.0 / 1.04).abs() < 1e-12);
    assert!((res.pv_investment_balance_tax - 0.34 * 0.06 * 50.0 / 1.06).abs() < 1e-12);
    // Hand derivation (Myers & Cohn 1987: loss tax shield discounted at r_L):
    //   PV(L)    = 100 / 1.04
    //   PV(IBT)  = 0.34 * 0.06 * 50 / 1.06 = 1.02 / 1.06
    //   PV(UWPT) = 0.34 P / 1.06 - 0.34 * 100 / 1.04
    //   P (1 - 0.34 / 1.06) = (100 - 34) / 1.04 + 1.02 / 1.06
    //   P = [66 * 1.06 / 1.04 + 1.02] / 0.72 = (69.96 / 1.04 + 1.02) / 0.72
    //     = 71.0208 / 0.7488 = 1233 / 13 = 94.846153846...
    // (pre-fix r_f-discounted loss shield gave 95.7542735.)
    assert!(
        (res.fair_premium - 1233.0 / 13.0).abs() < 1e-10,
        "P={}",
        res.fair_premium
    );
    assert!(
        (res.pv_underwriting_profit_tax - (0.34 * res.fair_premium / 1.06 - 34.0 / 1.04)).abs()
            < 1e-12
    );
    // Balance identity P = PV(L) + PV(E) + PV(IBT) + PV(UWPT).
    let rhs = res.pv_losses
        + res.pv_expenses
        + res.pv_investment_balance_tax
        + res.pv_underwriting_profit_tax;
    assert!((res.fair_premium - rhs).abs() < 1e-10);
}

#[test]
fn myers_cohn_reduces_to_rf_tax_discount_when_rl_equals_rf() {
    let spec = MyersCohnSpec {
        expected_losses: 100.0,
        loss_payout_pattern: vec![0.5, 0.5],
        expected_expenses: 20.0,
        pv_expenses: None,
        surplus_schedule: vec![50.0, 25.0],
        risk_free_rate: 0.05,
        loss_discount_rate: 0.05,
        tax_rate: 0.21,
        uw_tax_time: 1.0,
    };
    let res = myers_cohn_profit_load(&spec).expect("myers-cohn");
    let d_f = 1.0 / 1.05;
    let expected = (res.pv_losses + res.pv_expenses + res.pv_investment_balance_tax
        - 0.21 * d_f * 120.0)
        / (1.0 - 0.21 * d_f);
    assert!((res.fair_premium - expected).abs() < 1e-10);
}

#[test]
fn rate_capping_off_balance_hits_exact_target_and_detects_infeasible_caps() {
    let curr = [100.0, 200.0, 300.0, 400.0];
    let ind = [80.0, 250.0, 310.0, 520.0];
    let res =
        solve_capped_rate_off_balance(&curr, &ind, 0.05, -0.10, 0.15).expect("capped off-balance");
    assert!(
        (res.achieved_total_premium - res.target_total_premium).abs()
            <= 1e-9 * res.target_total_premium
    );
    for &chg in &res.capped_changes {
        assert!((-0.10 - 1e-12..=0.15 + 1e-12).contains(&chg));
    }

    // Infeasible target (+20% when max cap is +15%).
    assert!(solve_capped_rate_off_balance(&curr, &ind, 0.20, -0.10, 0.15).is_err());
}
