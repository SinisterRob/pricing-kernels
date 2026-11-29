use pricing_kernels::credibility::{
    HierarchicalRisk, HierarchicalSector, jewell_hierarchical_credibility,
};

#[test]
fn jewell_hierarchical_shrinks_risks_toward_sector_and_sectors_toward_grand_mean() {
    let sectors = vec![
        HierarchicalSector {
            label: Some("Manufacturing".into()),
            risks: vec![
                HierarchicalRisk {
                    label: Some("Light".into()),
                    losses: vec![80.0, 84.0, 76.0],
                    weights: vec![10.0, 12.0, 10.0],
                },
                HierarchicalRisk {
                    label: Some("Heavy".into()),
                    losses: vec![110.0, 118.0, 112.0],
                    weights: vec![15.0, 15.0, 14.0],
                },
            ],
        },
        HierarchicalSector {
            label: Some("Construction".into()),
            risks: vec![
                HierarchicalRisk {
                    label: Some("Residential".into()),
                    losses: vec![160.0, 170.0, 165.0],
                    weights: vec![20.0, 22.0, 18.0],
                },
                HierarchicalRisk {
                    label: Some("Commercial".into()),
                    losses: vec![210.0, 200.0, 215.0],
                    weights: vec![5.0, 6.0, 5.0],
                },
            ],
        },
    ];

    let res = jewell_hierarchical_credibility(&sectors).expect("jewell");
    assert!(res.epv > 0.0);
    assert!(res.within_sector_vhm > 0.0);
    assert!(res.between_sector_vhm > 0.0);

    for s in &res.sectors {
        assert!(s.sector_credibility > 0.0 && s.sector_credibility < 1.0);
        // Sector estimate lies strictly between grand mean and observed sector mean.
        let lo = res.grand_mean.min(s.sector_mean);
        let hi = res.grand_mean.max(s.sector_mean);
        assert!(s.sector_estimate >= lo - 1e-12 && s.sector_estimate <= hi + 1e-12);

        for r in &s.risks {
            assert!(r.credibility_z > 0.0 && r.credibility_z < 1.0);
            // Risk estimate lies strictly between sector estimate and observed risk mean.
            let r_lo = s.sector_estimate.min(r.observed_mean);
            let r_hi = s.sector_estimate.max(r.observed_mean);
            assert!(
                r.credibility_estimate >= r_lo - 1e-12 && r.credibility_estimate <= r_hi + 1e-12
            );
        }
    }
    // Larger exposure risk gets higher credibility weight than smaller risk.
    assert!(res.sectors[1].risks[0].credibility_z > res.sectors[1].risks[1].credibility_z);
}
