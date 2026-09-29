//! GMTrade-style virtual order book (VOB) pricing from on-chain market state and a ticker mid.

use {
    gmsol_model::{
        num::Unsigned,
        price::Price,
        BalanceExt, BaseMarketExt, PerpMarketExt, PositionImpactMarket,
    },
    gmsol_programs::{
        constants::{MARKET_DECIMALS, MARKET_USD_UNIT},
        model::MarketModel,
    },
    num_traits::{One, Zero},
};

/// GMTrade UI samples liquidity on this many log-spaced points (0.1% → 100%).
pub const DEFAULT_LIQUIDITY_SAMPLE_LEVELS: usize = 9;

/// MDS wire depth for GMTrade VOB (first rung of the log-spaced schedule).
pub const DEFAULT_VOB_WIRE_LEVELS: usize = 1;

/// Book-building configuration (book depth, decimals, liquidity sampling range).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GmtradeBookConfig {
    /// Number of rungs published on the wire (MDS currently uses [`DEFAULT_VOB_WIRE_LEVELS`]).
    pub book_depth: usize,
    /// Log-spaced cumulative schedule length matching GMTrade UI (typically 9).
    pub liquidity_sample_levels: usize,
    pub index_decimals: u8,
    /// First level samples this fraction of side liquidity (default 0.1%).
    pub min_liquidity_frac: f64,
    /// Last level samples this fraction of side liquidity (default 100%).
    pub max_liquidity_frac: f64,
    /// When set, ask side uses this cumulative USD size for a single level (ignores lpLong ladder).
    pub fixed_level_ask_usd: Option<f64>,
    /// When set, bid side uses this cumulative USD size for a single level (ignores lpShort ladder).
    pub fixed_level_bid_usd: Option<f64>,
    /// Which rung of the log-spaced ladder to publish on the wire (0 = smallest sample, e.g. 0.1%).
    pub wire_ladder_rung: usize,
}

impl Default for GmtradeBookConfig {
    fn default() -> Self {
        Self {
            book_depth: 16,
            liquidity_sample_levels: DEFAULT_LIQUIDITY_SAMPLE_LEVELS,
            index_decimals: 9,
            min_liquidity_frac: 0.001,
            max_liquidity_frac: 1.0,
            fixed_level_ask_usd: None,
            fixed_level_bid_usd: None,
            wire_ladder_rung: 0,
        }
    }
}

impl GmtradeBookConfig {
    pub fn new(book_depth: usize, index_decimals: u8) -> Self {
        Self::with_ladder(book_depth, DEFAULT_LIQUIDITY_SAMPLE_LEVELS, index_decimals)
    }

    /// Wire `book_depth` rungs using cumulatives from a longer UI-style log ladder.
    pub fn with_ladder(
        book_depth: usize,
        liquidity_sample_levels: usize,
        index_decimals: u8,
    ) -> Self {
        let sample = liquidity_sample_levels.max(2);
        let depth = book_depth.min(sample);
        Self {
            book_depth: depth,
            liquidity_sample_levels: sample,
            index_decimals,
            ..Default::default()
        }
    }

    /// Single-level VOB per side with fixed cumulative USD sizes (MDS override).
    pub fn with_fixed_side_usd(index_decimals: u8, ask_usd: f64, bid_usd: f64) -> Self {
        Self {
            book_depth: 1,
            index_decimals,
            fixed_level_ask_usd: Some(ask_usd),
            fixed_level_bid_usd: Some(bid_usd),
            wire_ladder_rung: 0,
            ..Default::default()
        }
    }

    pub fn uses_fixed_side_levels(&self) -> bool {
        self.fixed_level_ask_usd.is_some() || self.fixed_level_bid_usd.is_some()
    }
}

/// Wire quantity scale: `BookLevel.quantity` stores USD size in micro-units (1e-6 USD).
pub const QUANTITY_MICRO_USD_SCALE: f64 = 1_000_000.0;

pub fn usd_to_internal(usd: f64) -> u128 {
    (usd * MARKET_USD_UNIT as f64).round() as u128
}

pub fn usd_value(amount: u128) -> f64 {
    amount as f64 / MARKET_USD_UNIT as f64
}

pub fn ticker_mid_unit_from_usd(ticker_usd: f64, index_decimals: u8) -> u128 {
    usd_to_unit_price(ticker_usd, index_decimals)
}

pub fn format_index_price(unit_price: u128, index_decimals: u8) -> f64 {
    let scaled = unit_price as f64 * 10f64.powi(index_decimals as i32);
    scaled / MARKET_USD_UNIT as f64
}

pub fn size_usd_to_quantity(size_usd: f64) -> u64 {
    (size_usd * QUANTITY_MICRO_USD_SCALE).round().max(0.0) as u64
}

/// Log-spaced cumulative size levels from min to max fraction of side liquidity.
pub fn liquidity_size_levels(
    liquidity_internal: u128,
    levels: usize,
    min_frac: f64,
    max_frac: f64,
) -> Vec<u128> {
    if liquidity_internal == 0 || levels == 0 {
        return Vec::new();
    }

    let min_step = (liquidity_internal / 1000).max(MARKET_USD_UNIT);
    let min_log = min_frac.ln();
    let max_log = max_frac.ln();

    let mut sizes = Vec::with_capacity(levels);
    for i in 0..levels {
        let t = if levels == 1 {
            1.0
        } else {
            i as f64 / (levels - 1) as f64
        };
        let frac = (min_log + t * (max_log - min_log)).exp();
        let target = (liquidity_internal as f64 * frac).round() as u128;
        sizes.push(target.max(min_step));
    }

    sizes.sort_unstable();
    sizes.dedup();
    sizes
}

pub fn position_price_impact_usd(
    market: &MarketModel,
    is_long: bool,
    size_usd: u128,
) -> gmsol_model::Result<i128> {
    let size_delta = size_usd as i128;
    let (delta_long, delta_short) = if is_long {
        (size_delta, 0i128)
    } else {
        (0i128, size_delta)
    };

    let usd_one = One::one();
    let params = market.position_impact_params()?;
    Ok(market
        .open_interest()?
        .pool_delta_with_values(delta_long, delta_short, &usd_one, &usd_one)?
        .price_impact::<MARKET_DECIMALS>(&params)?
        .value)
}

/// GMTrade formula: `execution = ticker mid + price-impact offset`.
pub fn estimate_execution_price(
    market: &MarketModel,
    ticker_mid_unit: u128,
    size_usd: u128,
    is_long: bool,
    _index_decimals: u8,
) -> gmsol_model::Result<u128> {
    if size_usd.is_zero() {
        return Ok(ticker_mid_unit);
    }
    if ticker_mid_unit.is_zero() {
        return Err(gmsol_model::Error::InvalidArgument(
            "ticker mid price must be non-zero",
        ));
    }

    let index_token_price = Price {
        min: ticker_mid_unit,
        max: ticker_mid_unit,
    };
    let size_delta = size_usd as i128;

    let mut impact = position_price_impact_usd(market, is_long, size_usd)?;
    market.cap_positive_position_price_impact(&index_token_price, &size_delta, &mut impact)?;

    let price_impact_amount = if impact.is_positive() {
        impact
            .checked_div(ticker_mid_unit as i128)
            .ok_or(gmsol_model::Error::Computation(
                "calculating price impact amount",
            ))?
    } else {
        index_token_price
            .pick_price(false)
            .as_divisor_to_round_up_magnitude_div(&impact)
            .ok_or(gmsol_model::Error::Computation(
                "calculating price impact amount",
            ))?
    };

    let mut size_delta_in_tokens = if is_long {
        size_usd
            .checked_div(ticker_mid_unit)
            .ok_or(gmsol_model::Error::Computation(
                "calculating size delta in tokens",
            ))?
    } else {
        <u128 as Unsigned>::checked_round_up_div(&size_usd, &ticker_mid_unit)
            .ok_or(gmsol_model::Error::Computation(
                "calculating size delta in tokens",
            ))?
    };

    size_delta_in_tokens = if is_long {
        <u128 as Unsigned>::checked_add_with_signed(&size_delta_in_tokens, &price_impact_amount)
    } else {
        <u128 as Unsigned>::checked_sub_with_signed(&size_delta_in_tokens, &price_impact_amount)
    }
    .ok_or(gmsol_model::Error::Computation(
        "price impact larger than order size",
    ))?;

    let exec_unit = size_usd
        .checked_div(size_delta_in_tokens)
        .ok_or(gmsol_model::Error::Computation("calculating execution price"))?;

    Ok(exec_unit)
}

pub struct VobSideLevels {
    pub prices: Vec<f64>,
    pub quantities: Vec<u64>,
}

/// Full GMTrade UI log-spaced cumulative USD schedule (typically 9 rungs); wire uses one rung only.
pub fn liquidity_ladder_cumulative_sizes(
    liquidity_internal: u128,
    config: &GmtradeBookConfig,
) -> Vec<u128> {
    liquidity_size_levels(
        liquidity_internal,
        config.liquidity_sample_levels,
        config.min_liquidity_frac,
        config.max_liquidity_frac,
    )
}

/// Pick the single wire rung from a full ladder (`wire_ladder_rung`, clamped).
pub fn wire_cumulative_size_from_ladder(
    ladder: &[u128],
    config: &GmtradeBookConfig,
) -> Option<u128> {
    if ladder.is_empty() {
        return None;
    }
    let idx = config.wire_ladder_rung.min(ladder.len() - 1);
    ladder.get(idx).copied()
}

/// Build one side of the VOB (asks = long / lpLong, bids = short / lpShort).
pub fn build_vob_side_levels(
    market: &MarketModel,
    ticker_mid_unit: u128,
    liquidity_internal: u128,
    is_long: bool,
    config: &GmtradeBookConfig,
) -> gmsol_model::Result<VobSideLevels> {
    let total_size = if is_long {
        config
            .fixed_level_ask_usd
            .map(usd_to_internal)
    } else {
        config.fixed_level_bid_usd.map(usd_to_internal)
    };

    let total_size = match total_size {
        Some(fixed) => fixed,
        None => {
            let ladder = liquidity_ladder_cumulative_sizes(liquidity_internal, config);
            wire_cumulative_size_from_ladder(&ladder, config).ok_or(
                gmsol_model::Error::InvalidArgument("empty liquidity ladder"),
            )?
        }
    };

    if total_size == 0 {
        return Ok(VobSideLevels {
            prices: Vec::new(),
            quantities: Vec::new(),
        });
    }

    let exec_price = estimate_execution_price(
        market,
        ticker_mid_unit,
        total_size,
        is_long,
        config.index_decimals,
    )?;
    let price_usd = format_index_price(exec_price, config.index_decimals);
    let qty = size_usd_to_quantity(usd_value(total_size));

    Ok(VobSideLevels {
        prices: vec![price_usd],
        quantities: vec![qty],
    })
}

fn usd_to_unit_price(usd: f64, token_decimals: u8) -> u128 {
    let scaled = usd * MARKET_USD_UNIT as f64 / 10f64.powi(token_decimals as i32);
    scaled.round() as u128
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn liquidity_size_levels_are_monotonic() {
        let liq = usd_to_internal(1_000_000.0);
        let sizes = liquidity_size_levels(liq, 10, 0.001, 1.0);
        assert!(!sizes.is_empty());
        for w in sizes.windows(2) {
            assert!(w[1] >= w[0]);
        }
        assert!(*sizes.last().unwrap() <= liq);
    }

    #[test]
    fn wire_rung_selects_one_of_nine_ladder_samples() {
        let liq = usd_to_internal(425_900.0);
        let config = GmtradeBookConfig::with_ladder(DEFAULT_VOB_WIRE_LEVELS, 9, 9);
        let ladder = liquidity_ladder_cumulative_sizes(liq, &config);
        assert_eq!(ladder.len(), 9);

        let wire = wire_cumulative_size_from_ladder(&ladder, &config).unwrap();
        assert_eq!(wire, ladder[0]);
        assert!((usd_value(wire) / 425_900.0 - 0.001).abs() < 0.0005);

        let mut config_rung_3 = config;
        config_rung_3.wire_ladder_rung = 3;
        let wire_3 = wire_cumulative_size_from_ladder(&ladder, &config_rung_3).unwrap();
        assert_eq!(wire_3, ladder[3]);
        assert!(usd_value(wire_3) < usd_value(*ladder.last().unwrap()) * 0.05);
    }

    #[test]
    fn mds_wire_depth_one_matches_first_sample_rung() {
        let liq = usd_to_internal(425_900.0);
        let config = GmtradeBookConfig::with_ladder(DEFAULT_VOB_WIRE_LEVELS, 9, 9);
        assert_eq!(config.book_depth, 1);

        let ladder = liquidity_ladder_cumulative_sizes(liq, &config);
        let wire = wire_cumulative_size_from_ladder(&ladder, &config).unwrap();
        assert_eq!(wire, ladder[0]);
    }
}
