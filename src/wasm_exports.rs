//! C-ABI exports for browser WebAssembly builds (`--features wasm`).
//!
//! Numeric failures return `NaN`. Native unwind builds also catch panics at
//! each entry point. Browser builds use panic=abort, so traps cannot unwind.
//!
//! Fill the claim buffers on the calling thread before running a batch. Pointers
//! belong to that thread (one instance in single-threaded WASM). Never retain
//! them beyond its lifetime or write to them while a batch is running.

use crate::credibility::ClassicalCredibility;
use crate::experience::ncci_erp::calculate_ncci_from_claims;
use crate::experience::{ExperienceClaim, NcciErpSpec};
use crate::layers::{MbbefdCurve, SeverityDistribution};
use crate::trending::{RateChange, parallelogram_on_level_factor};
use std::cell::Cell;

const MAX_CLAIMS: usize = 256;

std::thread_local! {
    static CLAIM_AMOUNTS: Cell<[f64; MAX_CLAIMS]> = const { Cell::new([0.0; MAX_CLAIMS]) };
    static CLAIM_MED_ONLY: Cell<[u8; MAX_CLAIMS]> = const { Cell::new([0; MAX_CLAIMS]) };
}

// A custom panic payload can panic in Drop. A second ordinary panic
// message is safe to release. Never run another arbitrary destructor.
fn discard_panic(payload: Box<dyn std::any::Any + Send>) {
    if let Err(nested) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(payload)))
        && !nested.is::<String>()
        && !nested.is::<&'static str>()
    {
        std::mem::forget(nested);
    }
}

// Expand inside each extern function. Unwinding through the C ABI aborts.
macro_rules! guarded {
    ($fallback:expr, $body:expr) => {
        match std::panic::catch_unwind(|| $body) {
            Ok(value) => value,
            Err(payload) => {
                discard_panic(payload);
                $fallback
            }
        }
    };
}

macro_rules! numeric {
    ($result:expr) => {
        guarded!(
            f64::NAN,
            match $result {
                Ok(value) if value.is_finite() => value,
                _ => f64::NAN,
            }
        )
    };
}

/// Claim buffer capacity, or zero on a caught panic.
#[unsafe(no_mangle)]
pub extern "C" fn pk_max_claims() -> u32 {
    guarded!(0, MAX_CLAIMS as u32)
}

/// Address of the incurred amounts (`f64`), or null on a caught panic.
#[unsafe(no_mangle)]
pub extern "C" fn pk_claim_amounts_ptr() -> *mut f64 {
    guarded!(
        std::ptr::null_mut(),
        CLAIM_AMOUNTS.with(|buf| buf.as_ptr().cast())
    )
}

/// Address of medical-only flags (`u8`, nonzero means medical-only), or null on a caught panic.
#[unsafe(no_mangle)]
pub extern "C" fn pk_claim_med_only_ptr() -> *mut u8 {
    guarded!(
        std::ptr::null_mut(),
        CLAIM_MED_ONLY.with(|buf| buf.as_ptr().cast())
    )
}

macro_rules! pk_ilf_export {
    ($(#[$meta:meta])* $fn_name:ident ( $($arg:ident : f64),+ ) => $variant:ident { $($field:ident),+ }) => {
        $(#[$meta])*
        #[unsafe(no_mangle)]
        pub extern "C" fn $fn_name($($arg: f64),+, limit: f64, basic_limit: f64) -> f64 {
            numeric!(SeverityDistribution::$variant { $($field),+ }
                .increased_limits_factor(limit, basic_limit))
        }
    };
}

pk_ilf_export!(
    /// Compute Increased Limit Factor for a Lomax (Pareto Type II) severity distribution.
    pk_ilf_lomax(alpha: f64, theta: f64) => Lomax { alpha, theta }
);
pk_ilf_export!(
    /// Compute Increased Limit Factor for a Lognormal severity distribution.
    pk_ilf_lognormal(mu: f64, sigma: f64) => Lognormal { mu, sigma }
);
pk_ilf_export!(
    /// Compute Increased Limit Factor for a Gamma severity distribution.
    pk_ilf_gamma(shape: f64, scale: f64) => Gamma { shape, scale }
);
pk_ilf_export!(
    /// Compute Increased Limit Factor for a composite Spliced Gamma–Pareto severity distribution.
    pk_ilf_spliced_gamma_pareto(shape: f64, scale: f64, splice: f64, tail_alpha: f64)
        => SplicedGammaPareto { shape, scale, splice, tail_alpha }
);

/// Evaluate Swiss Re / Bernegger (1997) MBBEFD exposure curve `G(d)` for continuous `c >= 0`.
#[unsafe(no_mangle)]
pub extern "C" fn pk_mbbefd_swiss_re_g(c: f64, d: f64) -> f64 {
    numeric!(MbbefdCurve::from_swiss_re_c(c).and_then(|curve| curve.exposure_curve(d)))
}

/// Evaluate Swiss Re / Bernegger (1997) excess-of-loss layer exposure factor `G((A+L)/M) - G(A/M)`.
#[unsafe(no_mangle)]
pub extern "C" fn pk_mbbefd_layer_factor(c: f64, attachment: f64, limit: f64, mpl: f64) -> f64 {
    numeric!(
        MbbefdCurve::from_swiss_re_c(c)
            .and_then(|curve| curve.layer_exposure_factor(attachment, limit, mpl))
    )
}

/// Evaluate classical limited-fluctuation credibility weight `Z` for given full-credibility standard.
#[unsafe(no_mangle)]
pub extern "C" fn pk_classical_credibility(full_standard: f64, observed_volume: f64) -> f64 {
    numeric!(
        ClassicalCredibility {
            full_credibility_standard: full_standard,
        }
        .credibility(observed_volume)
    )
}

/// Evaluate single-change Calendar-Year earned parallelogram on-level factor.
#[unsafe(no_mangle)]
pub extern "C" fn pk_parallelogram_olf(
    calendar_year: f64,
    effective_date: f64,
    rate_factor: f64,
) -> f64 {
    numeric!(parallelogram_on_level_factor(
        calendar_year,
        &[RateChange {
            effective_date,
            rate_factor,
        }]
    ))
}

/// Compute NCCI Experience Modification Factor from the first `n_claims` entries
/// populated in `pk_claim_amounts_ptr` and `pk_claim_med_only_ptr`.
///
/// Returns `f64::NAN` if `n_claims > pk_max_claims()` or if any parameter is invalid.
#[unsafe(no_mangle)]
pub extern "C" fn pk_ncci_experience_mod(
    split_point: f64,
    expected_losses: f64,
    d_ratio: f64,
    weight_w: f64,
    ballast_b: f64,
    apply_era: u32,
    n_claims: u32,
) -> f64 {
    numeric!({
        let spec = NcciErpSpec {
            split_point,
            expected_losses,
            d_ratio,
            weight_w,
            ballast_b,
            apply_era: apply_era != 0,
        };
        claim_batch(&spec, n_claims as usize)
    })
}

fn claim_batch(spec: &NcciErpSpec, count: usize) -> Result<f64, crate::PricingError> {
    if count > MAX_CLAIMS {
        return Err(crate::PricingError::OutOfBounds(
            "claim buffer capacity exceeded",
        ));
    }
    CLAIM_AMOUNTS.with(|amounts| {
        CLAIM_MED_ONLY.with(|flags| {
            let amounts: &Cell<[f64]> = amounts;
            let flags: &Cell<[u8]> = flags;
            let claims = amounts
                .as_slice_of_cells()
                .iter()
                .zip(flags.as_slice_of_cells())
                .take(count)
                .map(|(amount, flag)| ExperienceClaim {
                    incurred: amount.get(),
                    is_medical_only: flag.get() != 0,
                });
            calculate_ncci_from_claims(spec, claims).map(|result| result.mod_factor)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(panic = "unwind")]
    #[test]
    fn native_guards_return_typed_sentinels() {
        struct PanicsOnDrop;
        impl Drop for PanicsOnDrop {
            fn drop(&mut self) {
                panic!("payload destructor");
            }
        }
        fn fail<T>() -> T {
            std::panic::panic_any(PanicsOnDrop)
        }
        assert!(numeric!(fail::<Result<f64, crate::PricingError>>()).is_nan());
        assert_eq!(guarded!(0, fail::<u32>()), 0);
        assert!(guarded!(std::ptr::null_mut(), fail::<*mut u8>()).is_null());
        assert!(numeric!(Ok::<_, ()>(f64::INFINITY)).is_nan());
        assert_eq!(pk_classical_credibility(4.0, 1.0), 0.5);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn claim_storage_is_local_to_the_calling_thread() {
        let batch = || pk_ncci_experience_mod(100.0, 100.0, 0.5, 1.0, 0.0, 1, 1);
        CLAIM_AMOUNTS.with(|buf| buf.set([100.0; MAX_CLAIMS]));
        CLAIM_MED_ONLY.with(|buf| buf.set([255; MAX_CLAIMS]));
        assert_eq!(batch(), 0.3);
        std::thread::spawn(move || {
            assert_eq!(batch(), 0.0);
            CLAIM_AMOUNTS.with(|buf| buf.set([75.0; MAX_CLAIMS]));
            assert_eq!(batch(), 0.75);
        })
        .join()
        .unwrap();
        assert_eq!(batch(), 0.3);
    }
}
