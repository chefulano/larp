//! Opt-in Tier-1 whitelisted Variable Rate Shading (`LARP_VRS_POLICY=off|deferred_zprepass_1x2`).
//!
//! Applies dynamic `1x2` shading via `ID3D12GraphicsCommandList5::RSSetShadingRate` to:
//! - Five audited full-screen deferred-lighting pixel shaders whose `SV_Target1` is packed
//!   float diffuse radiance (`R32_UINT`) and whose wave-wide light union stays conservative.
//! - Non-blacklisted opaque and Z-prepass (`DepthEnable && !DepthWrite && DepthFunc != ALWAYS`)
//!   geometry draws.
//!
//! Every blacklisted draw (UI/HUD targets, MSAA, alpha-tested/`discard`, `oMask`, sample-rate
//! or pull-model barycentrics, `FixedPosition`, UAV stores/atomics, POPS/ROV ordered sections,
//! replacement shaders, quad-masked draws, integer RTVs, or non-whitelisted screen passes) is
//! forced to `1x1 + [PASSTHROUGH, PASSTHROUGH]`. Pure runtime-only metadata with zero shader or
//! pipeline cache invalidation.

use std::ffi::OsStr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_SHADING_RATE, D3D12_SHADING_RATE_COMBINER, ID3D12GraphicsCommandList7,
};

/// D3D12 `D3D12_SHADING_RATE_1X1`.
pub(crate) const SHADING_RATE_1X1: u32 = 0x0;
/// D3D12 `D3D12_SHADING_RATE_1X2`.
pub(crate) const SHADING_RATE_1X2: u32 = 0x1;

/// D3D12 `D3D12_SHADING_RATE_COMBINER_PASSTHROUGH` (= Vulkan `KEEP`).
pub(crate) const COMBINER_PASSTHROUGH: u32 = 0;

/// Default D3D12 shading rate after command-list reset: `1x1` with `[PASSTHROUGH, PASSTHROUGH]`.
pub(crate) const DEFAULT_SHADING_RATE: (u32, [u32; 2]) = (
    SHADING_RATE_1X1,
    [COMBINER_PASSTHROUGH, COMBINER_PASSTHROUGH],
);

/// Coarse `1x2` shading rate with `[PASSTHROUGH, PASSTHROUGH]` combiners.
pub(crate) const COARSE_1X2_SHADING_RATE: (u32, [u32; 2]) = (
    SHADING_RATE_1X2,
    [COMBINER_PASSTHROUGH, COMBINER_PASSTHROUGH],
);

/// `SPI_PS_INPUT_ADDR` bits that mandate `1x1 + [PASSTHROUGH, PASSTHROUGH]`:
/// - bit 0: `PerspectiveSample`
/// - bit 3: `PerspectivePullModel`
/// - bit 4: `LinearSample`
/// - bit 14: `SampleCoverage`
/// - bit 15: `FixedPosition`
pub(crate) const PS_INPUT_ADDR_UNSAFE: u32 = (1 << 0) | (1 << 3) | (1 << 4) | (1 << 14) | (1 << 15);

/// `DB_SHADER_CONTROL` bits that mandate `1x1 + [PASSTHROUGH, PASSTHROUGH]`:
/// - bit 6: `KILL_ENABLE` (`discard`)
/// - bit 8: `MASK_EXPORT_ENABLE` (`oMask`)
pub(crate) const DB_SHADER_CONTROL_UNSAFE: u32 = (1 << 6) | (1 << 8);

/// GFX10 `HW_REG_POPS_PACKER` hwreg id (POPS / ROV ordered sections).
pub(crate) const HW_REG_POPS_PACKER: u16 = 25;

/// Minimum interval between periodic `LARP_VRS_POLICY` draw-routing summary logs.
const VRS_STATS_LOG_INTERVAL_SECS: u64 = 30;
/// Check the monotonic clock only once every 4096 draws so the per-draw hot path
/// never invokes a clock syscall.
const VRS_STATS_CHECK_MASK: u64 = 0xfff;

/// Words accepted by `LARP_VRS_POLICY`.
const POLICY_WORDS: [&str; 5] = ["0", "off", "false", "no", "deferred_zprepass_1x2"];

/// Host `D3D12_VARIABLE_SHADING_RATE_TIER` reported by `D3D12_FEATURE_D3D12_OPTIONS6`
/// (0 = not supported, 1 = tier 1, 2 = tier 2).
static HOST_VRS_TIER: AtomicU32 = AtomicU32::new(0);

/// Records the host device's `D3D12_VARIABLE_SHADING_RATE_TIER` from `OPTIONS6`.
pub(crate) fn set_host_tier(tier: u32) {
    HOST_VRS_TIER.store(tier, Ordering::Relaxed);
}

/// Returns the host device's `D3D12_VARIABLE_SHADING_RATE_TIER`.
#[inline]
pub(crate) fn host_tier() -> u32 {
    HOST_VRS_TIER.load(Ordering::Relaxed)
}

/// Emits `RSSetShadingRate` on `list7` if the host device supports at least VRS Tier 1.
/// On Tier 1, combiners are omitted (`None`) per the D3D12 specification; on Tier 2+,
/// both combiners are passed so any combiner state is explicitly set to `PASSTHROUGH`.
#[inline]
pub(crate) fn emit(list7: &ID3D12GraphicsCommandList7, rate: (u32, [u32; 2])) {
    let tier = host_tier();
    if tier < 1 {
        return;
    }
    let comb = [
        D3D12_SHADING_RATE_COMBINER(rate.1[0] as i32),
        D3D12_SHADING_RATE_COMBINER(rate.1[1] as i32),
    ];
    let combiners = (tier >= 2).then_some(comb.as_ptr());
    // SAFETY: an open list; `comb` holds 2 valid D3D12 combiners when Tier >= 2.
    unsafe {
        list7.RSSetShadingRate(D3D12_SHADING_RATE(rate.0 as i32), combiners);
    }
}

/// Opt-in Tier-1 per-draw VRS policy (`LARP_VRS_POLICY`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VrsPolicy {
    /// Disabled (default when `LARP_VRS_POLICY` is unset or off).
    Off,
    /// Tier-1 `1x2` on whitelisted deferred-lighting pixel shaders, non-blacklisted opaque
    /// draws, and non-blacklisted Z-prepass opaque draws; `1x1` everywhere else.
    DeferredZprepass1x2,
}

impl VrsPolicy {
    /// Parses `LARP_VRS_POLICY` using `larp_core::switch::word_in`. Unset, empty, off words,
    /// and unknown words (with one warning) all resolve to `Off`.
    pub(crate) fn parse(raw: Option<&OsStr>) -> Self {
        match larp_core::switch::word_in("LARP_VRS_POLICY", raw, &POLICY_WORDS) {
            Some("deferred_zprepass_1x2") => Self::DeferredZprepass1x2,
            _ => Self::Off,
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::DeferredZprepass1x2 => "deferred_zprepass_1x2",
        }
    }
}

/// Active Tier-1 VRS policy from `LARP_VRS_POLICY` (default `Off`).
#[inline]
pub(crate) fn policy() -> VrsPolicy {
    static POLICY: OnceLock<VrsPolicy> = OnceLock::new();
    *POLICY.get_or_init(|| {
        let p = VrsPolicy::parse(std::env::var_os("LARP_VRS_POLICY").as_deref());
        if p != VrsPolicy::Off {
            tracing::info!(policy = p.as_str(), "LARP_VRS_POLICY active");
        }
        p
    })
}

/// Whether a render-target size belongs to the UI/HUD composite pass (`3840x2160`,
/// or `1920x1080` while an upscaler renders 3D below native output resolution).
#[inline]
pub(crate) const fn is_ui_target_size(width: u64, height: u32, downscaling: bool) -> bool {
    (width == 3840 && height == 2160) || (width == 1920 && height == 1080 && downscaling)
}

/// Pure header-bit check for mandatory `1x1` pixel shader safety conditions.
#[inline]
pub(crate) const fn ps_header_vrs_unsafe(
    input_addr: u32,
    db_shader_control: u32,
    writes_uav: bool,
    has_pops: bool,
) -> bool {
    (input_addr & PS_INPUT_ADDR_UNSAFE) != 0
        || (db_shader_control & DB_SHADER_CONTROL_UNSAFE) != 0
        || writes_uav
        || has_pops
}

/// Classification bucket for periodic lock-free draw-routing statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VrsDrawBucket {
    OneByOneUnsafe,
    OneByOneClean,
    OneByTwo,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VrsStatsSnapshot {
    pub(crate) draws_1x1_unsafe: u64,
    pub(crate) draws_1x1_ui: u64,
    pub(crate) draws_1x1_clean: u64,
    pub(crate) draws_1x2: u64,
}

impl VrsStatsSnapshot {
    #[inline]
    pub(crate) const fn total(self) -> u64 {
        self.draws_1x1_unsafe + self.draws_1x1_clean + self.draws_1x2
    }

    #[inline]
    pub(crate) const fn coarse(self) -> u64 {
        self.draws_1x2
    }
}

/// Lock-free relaxed atomic draw-routing counters with rate-limited summary logging.
struct VrsStats {
    draws_1x1_unsafe: AtomicU64,
    draws_1x1_ui: AtomicU64,
    draws_1x1_clean: AtomicU64,
    draws_1x2: AtomicU64,
    draws_total: AtomicU64,
    last_log_secs: AtomicU64,
}

static VRS_STATS_START: OnceLock<Instant> = OnceLock::new();
static VRS_STATS: VrsStats = VrsStats::new();

impl VrsStats {
    const fn new() -> Self {
        Self {
            draws_1x1_unsafe: AtomicU64::new(0),
            draws_1x1_ui: AtomicU64::new(0),
            draws_1x1_clean: AtomicU64::new(0),
            draws_1x2: AtomicU64::new(0),
            draws_total: AtomicU64::new(0),
            last_log_secs: AtomicU64::new(0),
        }
    }

    #[inline]
    fn record_bucket(&self, bucket: VrsDrawBucket, is_ui: bool) -> u64 {
        if is_ui {
            self.draws_1x1_ui.fetch_add(1, Ordering::Relaxed);
        }
        match bucket {
            VrsDrawBucket::OneByOneUnsafe => {
                self.draws_1x1_unsafe.fetch_add(1, Ordering::Relaxed);
            }
            VrsDrawBucket::OneByOneClean => {
                self.draws_1x1_clean.fetch_add(1, Ordering::Relaxed);
            }
            VrsDrawBucket::OneByTwo => {
                self.draws_1x2.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.draws_total.fetch_add(1, Ordering::Relaxed)
    }

    #[inline]
    fn record(&self, policy: VrsPolicy, bucket: VrsDrawBucket, is_ui: bool) {
        if policy == VrsPolicy::Off {
            return;
        }
        let n = self.record_bucket(bucket, is_ui);
        if (n & VRS_STATS_CHECK_MASK) == 0 {
            self.maybe_log(policy);
        }
    }

    fn snapshot(&self) -> VrsStatsSnapshot {
        VrsStatsSnapshot {
            draws_1x1_unsafe: self.draws_1x1_unsafe.load(Ordering::Relaxed),
            draws_1x1_ui: self.draws_1x1_ui.load(Ordering::Relaxed),
            draws_1x1_clean: self.draws_1x1_clean.load(Ordering::Relaxed),
            draws_1x2: self.draws_1x2.load(Ordering::Relaxed),
        }
    }

    fn try_claim_log_window(&self, elapsed_secs: u64) -> bool {
        let prev = self.last_log_secs.load(Ordering::Relaxed);
        elapsed_secs.saturating_sub(prev) >= VRS_STATS_LOG_INTERVAL_SECS
            && self
                .last_log_secs
                .compare_exchange(prev, elapsed_secs, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
    }

    #[cold]
    #[inline(never)]
    fn maybe_log(&self, policy: VrsPolicy) {
        let start = VRS_STATS_START.get_or_init(Instant::now);
        let elapsed = start.elapsed().as_secs();
        if self.try_claim_log_window(elapsed) {
            let s = self.snapshot();
            let total = s.total();
            let coarse = s.coarse();
            let pct = |n: u64| {
                if total == 0 {
                    0.0
                } else {
                    (n as f64) * 100.0 / (total as f64)
                }
            };
            tracing::info!(
                policy = policy.as_str(),
                elapsed_s = elapsed,
                total,
                coarse,
                blacklisted = s.draws_1x1_unsafe,
                ui_1x1 = s.draws_1x1_ui,
                draws_1x1_clean = s.draws_1x1_clean,
                draws_1x2 = s.draws_1x2,
                "LARP_VRS_POLICY draw stats: total={} coarse_1x2={} ({:.1}%) blacklisted={} ({:.1}%) ui_1x1={} ({:.1}%) 1x1_clean={}",
                total,
                coarse,
                pct(coarse),
                s.draws_1x1_unsafe,
                pct(s.draws_1x1_unsafe),
                s.draws_1x1_ui,
                pct(s.draws_1x1_ui),
                s.draws_1x1_clean,
            );
        }
    }
}

/// Computes the effective `(shading_rate, combiners)` and its stats bucket in one pass.
///
/// Safety contract: whenever `policy == Off` or `draw_unsafe` is true, ALWAYS returns
/// `(SHADING_RATE_1X1, [COMBINER_PASSTHROUGH, COMBINER_PASSTHROUGH])`.
#[inline]
pub(crate) const fn classify_shading_rate(
    policy: VrsPolicy,
    draw_unsafe: bool,
    is_opaque: bool,
    is_deferred: bool,
    is_zprepass_opaque: bool,
) -> ((u32, [u32; 2]), VrsDrawBucket) {
    if draw_unsafe {
        return (DEFAULT_SHADING_RATE, VrsDrawBucket::OneByOneUnsafe);
    }
    match policy {
        VrsPolicy::Off => (DEFAULT_SHADING_RATE, VrsDrawBucket::OneByOneUnsafe),
        VrsPolicy::DeferredZprepass1x2 => {
            if is_deferred || is_opaque || is_zprepass_opaque {
                (COARSE_1X2_SHADING_RATE, VrsDrawBucket::OneByTwo)
            } else {
                (DEFAULT_SHADING_RATE, VrsDrawBucket::OneByOneClean)
            }
        }
    }
}

/// Per-command-list VRS state tracking host-emitted shading rate to deduplicate
/// redundant `RSSetShadingRate` calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VrsTracker {
    pub(crate) emitted_shading_rate: (u32, [u32; 2]),
}

impl Default for VrsTracker {
    fn default() -> Self {
        Self {
            emitted_shading_rate: DEFAULT_SHADING_RATE,
        }
    }
}

impl VrsTracker {
    /// Resolves the shading rate for an upcoming draw and returns `Some(rate)` only
    /// when `RSSetShadingRate` must be emitted to update host state.
    #[inline]
    pub(crate) fn resolve_for_draw(
        &mut self,
        policy: VrsPolicy,
        draw_unsafe: bool,
        is_ui: bool,
        is_opaque: bool,
        is_deferred: bool,
        is_zprepass_opaque: bool,
    ) -> Option<(u32, [u32; 2])> {
        if policy == VrsPolicy::Off {
            return None;
        }
        let (desired, bucket) = classify_shading_rate(
            policy,
            draw_unsafe,
            is_opaque,
            is_deferred,
            is_zprepass_opaque,
        );
        VRS_STATS.record(policy, bucket, is_ui);
        if desired != self.emitted_shading_rate {
            self.emitted_shading_rate = desired;
            Some(desired)
        } else {
            None
        }
    }

    /// After a host command-list cut (`State::set_again`) or internal pass that restored
    /// `DEFAULT_SHADING_RATE`, the host list starts at `1x1 + [PASSTHROUGH, PASSTHROUGH]`.
    #[inline]
    pub(crate) fn on_host_list_cut(&mut self) {
        self.emitted_shading_rate = DEFAULT_SHADING_RATE;
    }

    /// Command-list reset: clears tracked emitted shading rate back to `1x1`.
    #[inline]
    pub(crate) fn reset(&mut self) {
        self.emitted_shading_rate = DEFAULT_SHADING_RATE;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_str(value: &str) -> VrsPolicy {
        VrsPolicy::parse(Some(OsStr::new(value)))
    }

    #[test]
    fn policy_parsing_defaults_to_off_and_accepts_deferred_zprepass_1x2() {
        assert_eq!(VrsPolicy::parse(None), VrsPolicy::Off);
        for value in ["", " ", "off", "OFF", "0", "false", "no", "1", "native", "unknown"] {
            assert_eq!(parse_str(value), VrsPolicy::Off, "{value:?} must parse as Off");
        }
        for value in [
            "deferred_zprepass_1x2",
            "DEFERRED_ZPREPASS_1X2",
            " deferred_zprepass_1x2 ",
            "deferred_zprepass_1x2\r",
        ] {
            assert_eq!(
                parse_str(value),
                VrsPolicy::DeferredZprepass1x2,
                "{value:?} must parse as DeferredZprepass1x2"
            );
        }
        assert_eq!(VrsPolicy::Off.as_str(), "off");
        assert_eq!(VrsPolicy::DeferredZprepass1x2.as_str(), "deferred_zprepass_1x2");
    }

    #[test]
    fn every_blacklist_bit_forces_1x1_and_passthrough_combiners() {
        let unsafe_ps_cases = [
            ("PerspectiveSample", ps_header_vrs_unsafe(1 << 0, 0, false, false)),
            ("PerspectivePullModel", ps_header_vrs_unsafe(1 << 3, 0, false, false)),
            ("LinearSample", ps_header_vrs_unsafe(1 << 4, 0, false, false)),
            ("SampleCoverage", ps_header_vrs_unsafe(1 << 14, 0, false, false)),
            ("FixedPosition", ps_header_vrs_unsafe(1 << 15, 0, false, false)),
            ("KILL_ENABLE(discard)", ps_header_vrs_unsafe(0, 1 << 6, false, false)),
            ("MASK_EXPORT_ENABLE(oMask)", ps_header_vrs_unsafe(0, 1 << 8, false, false)),
            ("UAV store/atomic", ps_header_vrs_unsafe(0, 0, true, false)),
            ("POPS packer", ps_header_vrs_unsafe(0, 0, false, true)),
        ];
        for (name, unsafe_flag) in unsafe_ps_cases {
            assert!(unsafe_flag, "blacklist bit {name} must mark ps_vrs_unsafe");
            assert_eq!(
                classify_shading_rate(VrsPolicy::DeferredZprepass1x2, unsafe_flag, true, true, true),
                (DEFAULT_SHADING_RATE, VrsDrawBucket::OneByOneUnsafe),
                "{name} must force 1x1 + [PASSTHROUGH, PASSTHROUGH]"
            );
        }
        let safe_input_addr = (1 << 1) | (1 << 2) | (1 << 5) | (1 << 6) | (0xf << 8) | (1 << 12);
        assert!(!ps_header_vrs_unsafe(safe_input_addr, 1 << 12, false, false));
    }

    #[test]
    fn deferred_zprepass_1x2_whitelists_eligible_passes_and_protects_unsafe_draws() {
        // Default Off never requests coarse shading.
        assert_eq!(
            classify_shading_rate(VrsPolicy::Off, false, true, true, true),
            (DEFAULT_SHADING_RATE, VrsDrawBucket::OneByOneUnsafe)
        );

        // Eligible passes under DeferredZprepass1x2 emit 1x2.
        for (is_opaque, is_deferred, is_zprepass_opaque) in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
            (true, false, true),
        ] {
            assert_eq!(
                classify_shading_rate(
                    VrsPolicy::DeferredZprepass1x2,
                    false,
                    is_opaque,
                    is_deferred,
                    is_zprepass_opaque,
                ),
                (COARSE_1X2_SHADING_RATE, VrsDrawBucket::OneByTwo)
            );
            // Any draw_unsafe condition (UI, MSAA, partial quad, empty targets, unsafe PS) overrides to 1x1.
            assert_eq!(
                classify_shading_rate(
                    VrsPolicy::DeferredZprepass1x2,
                    true,
                    is_opaque,
                    is_deferred,
                    is_zprepass_opaque,
                ),
                (DEFAULT_SHADING_RATE, VrsDrawBucket::OneByOneUnsafe)
            );
        }

        // Clean non-whitelisted draws (e.g. blended decals/translucency) remain at 1x1.
        assert_eq!(
            classify_shading_rate(VrsPolicy::DeferredZprepass1x2, false, false, false, false),
            (DEFAULT_SHADING_RATE, VrsDrawBucket::OneByOneClean)
        );
    }

    #[test]
    fn ui_target_size_protects_4k_and_downscaled_1080p_ui() {
        // 4K UI composite is always protected at 1x1.
        assert!(is_ui_target_size(3840, 2160, false));
        assert!(is_ui_target_size(3840, 2160, true));
        // 1080p target is UI when an upscaler renders 3D below 1080p, not when rendering native 1080p 3D.
        assert!(is_ui_target_size(1920, 1080, true));
        assert!(!is_ui_target_size(1920, 1080, false));
        // Typical 3D render targets remain eligible.
        assert!(!is_ui_target_size(1280, 720, true));
        assert!(!is_ui_target_size(1600, 900, true));
        assert!(!is_ui_target_size(960, 540, true));
    }

    #[test]
    fn tracker_deduplicates_emissions_and_restores_default_on_unsafe_cut_and_reset() {
        let mut tracker = VrsTracker::default();
        assert_eq!(tracker.emitted_shading_rate, DEFAULT_SHADING_RATE);

        // Policy Off never emits.
        assert_eq!(
            tracker.resolve_for_draw(VrsPolicy::Off, false, false, true, true, true),
            None
        );

        // First eligible DefLit draw emits 1x2.
        assert_eq!(
            tracker.resolve_for_draw(VrsPolicy::DeferredZprepass1x2, false, false, false, true, false),
            Some(COARSE_1X2_SHADING_RATE)
        );
        // Back-to-back eligible Z-prepass draw deduplicates (no redundant state call).
        assert_eq!(
            tracker.resolve_for_draw(VrsPolicy::DeferredZprepass1x2, false, false, false, false, true),
            None
        );
        // UI/unsafe draw restores 1x1 + [PASSTHROUGH, PASSTHROUGH].
        assert_eq!(
            tracker.resolve_for_draw(VrsPolicy::DeferredZprepass1x2, true, true, false, true, false),
            Some(DEFAULT_SHADING_RATE)
        );
        // Second UI draw stays at 1x1 without redundant emission.
        assert_eq!(
            tracker.resolve_for_draw(VrsPolicy::DeferredZprepass1x2, true, true, false, false, false),
            None
        );
        // Eligible opaque draw switches back to 1x2.
        assert_eq!(
            tracker.resolve_for_draw(VrsPolicy::DeferredZprepass1x2, false, false, true, false, false),
            Some(COARSE_1X2_SHADING_RATE)
        );
        // Host command-list cut resets tracked emitted state to 1x1 so the new list re-emits 1x2.
        tracker.on_host_list_cut();
        assert_eq!(tracker.emitted_shading_rate, DEFAULT_SHADING_RATE);
        assert_eq!(
            tracker.resolve_for_draw(VrsPolicy::DeferredZprepass1x2, false, false, true, false, false),
            Some(COARSE_1X2_SHADING_RATE)
        );
        // Clean non-whitelisted draw restores 1x1.
        assert_eq!(
            tracker.resolve_for_draw(VrsPolicy::DeferredZprepass1x2, false, false, false, false, false),
            Some(DEFAULT_SHADING_RATE)
        );
        // Reset clears tracked state.
        let _ = tracker.resolve_for_draw(VrsPolicy::DeferredZprepass1x2, false, false, false, true, false);
        assert_eq!(tracker.emitted_shading_rate, COARSE_1X2_SHADING_RATE);
        tracker.reset();
        assert_eq!(tracker.emitted_shading_rate, DEFAULT_SHADING_RATE);
    }

    #[test]
    fn vrs_stats_counters_ui_and_30s_rate_limit() {
        let stats = VrsStats::new();
        stats.record_bucket(VrsDrawBucket::OneByOneUnsafe, true);
        stats.record_bucket(VrsDrawBucket::OneByOneUnsafe, false);
        stats.record_bucket(VrsDrawBucket::OneByOneClean, false);
        stats.record_bucket(VrsDrawBucket::OneByOneClean, false);
        stats.record_bucket(VrsDrawBucket::OneByTwo, false);
        stats.record_bucket(VrsDrawBucket::OneByTwo, false);
        stats.record_bucket(VrsDrawBucket::OneByTwo, false);

        let snap = stats.snapshot();
        assert_eq!(snap.draws_1x1_unsafe, 2);
        assert_eq!(snap.draws_1x1_ui, 1);
        assert_eq!(snap.draws_1x1_clean, 2);
        assert_eq!(snap.draws_1x2, 3);
        assert_eq!(snap.coarse(), 3);
        assert_eq!(snap.total(), 7);

        assert!(!stats.try_claim_log_window(0));
        assert!(!stats.try_claim_log_window(29));
        assert!(stats.try_claim_log_window(30));
        assert!(!stats.try_claim_log_window(30));
        assert!(!stats.try_claim_log_window(59));
        assert!(stats.try_claim_log_window(60));
        assert!(!stats.try_claim_log_window(89));
    }
}
