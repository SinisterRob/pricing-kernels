#![doc = include_str!("../README.md")]
#![cfg_attr(not(feature = "wasm"), forbid(unsafe_code))]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::neg_cmp_op_on_partial_ord)]
#![warn(missing_docs)]

pub mod classification;
pub mod credibility;
pub mod datasets;
pub mod error;
pub mod experience;
pub mod layers;
pub(crate) mod linalg;
pub mod prelude;
pub(crate) mod special;
pub mod trending;
pub mod underwriting_risk;
pub(crate) mod validate;

pub use classification::{DesignMatrix, RatingTable};
pub use credibility::CredibilityPanel;
pub use error::{PricingError, Result};
pub use layers::{CommercialLayer, LayerTower, SeverityDistribution};
pub use trending::RateIndicationSpec;
pub use underwriting_risk::{EventLossTable, ScenarioMatrix, YearLossTable};

#[cfg(feature = "wasm")]
#[doc(hidden)]
pub mod wasm_exports;

/// Declarative constructor for a validated [`crate::layers::LayerTower`].
///
/// Syntax: `tower![ limit xs attachment @ participation, ... ]` (omitting `@ participation`
/// defaults to `1.0` = 100% share). Returns `Result<LayerTower, PricingError>`.
///
/// # Example
/// ```rust
/// use pricing_kernels::{prelude::*, tower};
///
/// let t = tower![
///     500_000.0 xs 500_000.0,
///     4_000_000.0 xs 1_000_000.0 @ 0.5,
/// ]?;
/// assert_eq!(t.len(), 2);
/// # Ok::<(), PricingError>(())
/// ```
#[macro_export]
macro_rules! tower {
    ( $( $limit:tt xs $attachment:tt $( @ $share:tt )? ),+ $(,)? ) => {{
        (|| -> ::core::result::Result<$crate::layers::LayerTower, $crate::error::PricingError> {
            let mut layers = ::std::vec::Vec::new();
            $(
                let share: f64 = $crate::__tower_share!($( $share )?);
                layers.push($crate::layers::CommercialLayer::try_new(
                    ($attachment) as f64,
                    ($limit) as f64,
                    share,
                )?);
            )+
            $crate::layers::LayerTower::try_new(layers)
        })()
    }};
}

#[doc(hidden)]
#[macro_export]
macro_rules! __tower_share {
    () => {
        1.0_f64
    };
    ($share:expr) => {
        ($share) as f64
    };
}

/// Declarative constructor for a `Vec<RateChange>` on-level rate schedule.
///
/// Syntax: `rate_changes![ effective_date => rate_factor, ... ]`.
///
/// # Example
/// ```rust
/// use pricing_kernels::{prelude::*, rate_changes};
///
/// let changes = rate_changes![2021.5 => 1.10, 2022.25 => 1.05];
/// let olf = parallelogram_on_level_factor(2022.0, &changes)?;
/// assert!(olf > 1.0);
/// # Ok::<(), PricingError>(())
/// ```
#[macro_export]
macro_rules! rate_changes {
    ( $( $date:expr => $factor:expr ),* $(,)? ) => {{
        vec![
            $(
                $crate::trending::RateChange {
                    effective_date: ($date) as f64,
                    rate_factor: ($factor) as f64,
                }
            ),*
        ]
    }};
}
