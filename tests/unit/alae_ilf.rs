use pricing_kernels::layers::{
    AlaeDependenceModel, AlaePolicyTreatment, SeverityDistribution, alae_aware_ilf,
    alae_loss_severity,
};

#[test]
fn golden_pareto_ii_proportional_alae_ilf_and_ordering() {
    // Pareto II (alpha = 2, lambda = 100_000), proportional ALAE k = 0.20,
    // B = 100_000, L = 500_000.
    let sev = SeverityDistribution::Lomax {
        alpha: 2.0,
        theta: 100_000.0,
    };
    let dep = AlaeDependenceModel::Proportional { k: 0.20 };
    let b = 100_000.0;
    let l = 500_000.0;

    let pro = alae_aware_ilf(&sev, b, l, dep, AlaePolicyTreatment::ProRata).expect("pro");
    let add = alae_aware_ilf(&sev, b, l, dep, AlaePolicyTreatment::InAddition).expect("add");
    let inc = alae_aware_ilf(&sev, b, l, dep, AlaePolicyTreatment::Included).expect("inc");

    assert!((pro.basic_las - 60_000.0).abs() < 1e-6);
    assert!((pro.increased_las - 100_000.0).abs() < 1e-6);
    assert!((pro.ilf - (5.0 / 3.0)).abs() < 1e-8);

    assert!((add.basic_las - 70_000.0).abs() < 1e-6);
    assert!((add.increased_las - (83_333.333_333_333_33 + 20_000.0)).abs() < 1e-4);
    assert!((add.ilf - 1.476_190_48).abs() < 1e-6);

    assert!((inc.basic_las - 54_545.454_545).abs() < 1e-4);
    assert!((inc.increased_las - 96_774.193_548).abs() < 1e-4);
    assert!((inc.ilf - 1.774_193_55).abs() < 1e-6);

    // Exact LAS ordering: LAS_inc <= LAS_pro <= LAS_add at both B and L.
    assert!(inc.basic_las <= pro.basic_las && pro.basic_las <= add.basic_las);
    assert!(inc.increased_las <= pro.increased_las && pro.increased_las <= add.increased_las);
    // Proportional ALAE ILF ordering for Pareto II: ILF_add <= ILF_pro <= ILF_inc.
    assert!(add.ilf <= pro.ilf && pro.ilf <= inc.ilf);
}

#[test]
fn power_law_and_bivariate_lognormal_satisfy_las_ordering_and_concavity() {
    let sev = SeverityDistribution::Lognormal {
        mu: 10.0,
        sigma: 1.2,
    };
    let dep_pw = AlaeDependenceModel::PowerLaw {
        c: 1.5,
        gamma: 0.75,
    };
    for lim in [50_000.0, 250_000.0, 1_000_000.0] {
        let inc =
            alae_loss_severity(&sev, lim, dep_pw, AlaePolicyTreatment::Included).expect("inc");
        let pro = alae_loss_severity(&sev, lim, dep_pw, AlaePolicyTreatment::ProRata).expect("pro");
        let add =
            alae_loss_severity(&sev, lim, dep_pw, AlaePolicyTreatment::InAddition).expect("add");
        assert!(inc <= pro + 1e-6 && pro <= add + 1e-6);
    }

    let dep_biv = AlaeDependenceModel::BivariateLognormal {
        mu_x: 10.0,
        sigma_x: 1.0,
        mu_a: 8.5,
        sigma_a: 0.8,
        rho: 0.65,
    };
    let sev_biv = dep_biv.indemnity_marginal().expect("bivariate marginal");
    assert!(
        alae_loss_severity(&sev, 100_000.0, dep_biv, AlaePolicyTreatment::Included).is_err(),
        "conflicting severity must be rejected"
    );
    let l1 = 100_000.0;
    let l2 = 200_000.0;
    let l3 = 300_000.0;
    for tr in [
        AlaePolicyTreatment::Included,
        AlaePolicyTreatment::ProRata,
        AlaePolicyTreatment::InAddition,
    ] {
        let s1 = alae_loss_severity(&sev_biv, l1, dep_biv, tr).expect("s1");
        let s2 = alae_loss_severity(&sev_biv, l2, dep_biv, tr).expect("s2");
        let s3 = alae_loss_severity(&sev_biv, l3, dep_biv, tr).expect("s3");
        assert!(s1 < s2 && s2 < s3);
        // Concavity: diminishing marginal cost.
        assert!((s3 - s2) <= (s2 - s1) + 1e-6);
    }
}
