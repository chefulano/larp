use std::cell::{Cell, RefCell};

use windows::Win32::Foundation::{E_ABORT, E_INVALIDARG};

use super::{Fallback, GraphicsState, with_rect_fallback};

/// A state with one input element per record: `[semantic_index, format,
/// input_slot, aligned_byte_offset, input_slot_class, instance_data_step_rate]`.
fn state_with(fields: &[[u32; 6]]) -> GraphicsState {
    let names: Vec<_> = fields
        .iter()
        .map(|f| std::ffi::CString::new(format!("SEM{}", f[0])).unwrap())
        .collect();
    let mut graphics = GraphicsState::default();
    graphics.set_input_layout(names, fields.iter().copied());
    graphics
}

const PER_VERTEX: u32 = 0;

#[test]
fn elements_keeps_the_offsets_of_valid_records() {
    // A 4-byte format at offset 16, then an appended 4-byte element: the
    // offsets the pre-fix code produced must be the ones it still produces.
    let graphics = state_with(&[
        [0, 41, 0, 16, PER_VERTEX, 0],
        [1, 41, 0, u32::MAX, PER_VERTEX, 0],
    ]);
    let elements = graphics.elements();
    assert_eq!(elements.len(), 2);
    assert_eq!(elements[0].offset, 16);
    assert_eq!(elements[1].offset, 20);
    assert_eq!(elements[0].slot, 0);
    assert_eq!(elements[1].slot, 0);
}

#[test]
fn elements_saturates_the_running_offset_near_u32_max() {
    // A record with AlignedByteOffset = u32::MAX - 1 and a 4-byte format,
    // then an appended element: pre-fix the running offset panicked in
    // debug and wrapped to 2 in release, so the appended element read
    // offset 2; it must now saturate at u32::MAX.
    let graphics = state_with(&[
        [0, 41, 0, u32::MAX - 1, PER_VERTEX, 0],
        [1, 41, 0, u32::MAX, PER_VERTEX, 0],
    ]);
    let elements = graphics.elements();
    assert_eq!(elements.len(), 2);
    assert_eq!(elements[0].offset, u32::MAX - 1);
    assert_eq!(elements[1].offset, u32::MAX);
}

/// What a creation does: made, refused by the host, or passed over
/// because its blob is on disk (`super::super::blobs::unless_on_disk`).
#[derive(Clone, Copy)]
enum Outcome {
    Made,
    Refused,
    PassedOver,
}

/// Runs [`with_rect_fallback`] with creations that end as `outcomes`, in
/// order; returns how it ended, the stages asked for, and the retries.
fn run(gs: bool, outcomes: &[Outcome]) -> (Fallback<u32>, Vec<bool>, u32) {
    // Like `super::super::blobs::passed_over`: about the last creation.
    let passed = Cell::new(false);
    let asked = RefCell::new(Vec::new());
    let retries = Cell::new(0);
    let made = with_rect_fallback(
        gs,
        |with_gs| {
            let mut asked = asked.borrow_mut();
            let outcome = outcomes[asked.len()];
            asked.push(with_gs);
            passed.set(matches!(outcome, Outcome::PassedOver));
            match outcome {
                Outcome::Made => Ok(7),
                Outcome::Refused => Err(E_INVALIDARG.into()),
                Outcome::PassedOver => Err(E_ABORT.into()),
            }
        },
        || passed.get(),
        || retries.set(retries.get() + 1),
    );
    (made, asked.into_inner(), retries.get())
}

#[test]
fn the_fallback_without_the_geometry_stage_passed_over_is_not_refused() {
    // The geometry stage refused, the pipeline without it on disk: a warm
    // start, nothing for the host to refuse.
    let (made, asked, retries) = run(true, &[Outcome::Refused, Outcome::PassedOver]);
    assert!(matches!(made, Fallback::PassedOver), "{made:?}");
    assert_eq!(asked, [true, false]);
    assert_eq!(retries, 1);
}

#[test]
fn a_pipeline_passed_over_with_the_geometry_stage_is_not_tried_without_it() {
    let (made, asked, retries) = run(true, &[Outcome::PassedOver]);
    assert!(matches!(made, Fallback::PassedOver), "{made:?}");
    assert_eq!(asked, [true]);
    assert_eq!(retries, 0);
}

#[test]
fn a_geometry_stage_the_host_refuses_falls_back_without_it() {
    let (made, asked, retries) = run(true, &[Outcome::Refused, Outcome::Made]);
    assert!(matches!(made, Fallback::Made(7, false)), "{made:?}");
    assert_eq!(asked, [true, false]);
    assert_eq!(retries, 1);
}

#[test]
fn refused_with_and_without_the_geometry_stage_is_refused() {
    let (made, asked, _) = run(true, &[Outcome::Refused, Outcome::Refused]);
    assert!(
        matches!(made, Fallback::Refused(ref e) if e.code() == E_INVALIDARG),
        "{made:?}"
    );
    assert_eq!(asked, [true, false]);
}

#[test]
fn a_pipeline_made_with_the_geometry_stage_keeps_it() {
    let (made, asked, retries) = run(true, &[Outcome::Made]);
    assert!(matches!(made, Fallback::Made(7, true)), "{made:?}");
    assert_eq!(asked, [true]);
    assert_eq!(retries, 0);
}

#[test]
fn without_a_geometry_stage_a_refusal_is_not_retried() {
    let (made, asked, retries) = run(false, &[Outcome::Refused]);
    assert!(matches!(made, Fallback::Refused(_)), "{made:?}");
    assert_eq!(asked, [false]);
    assert_eq!(retries, 0);
    let (made, ..) = run(false, &[Outcome::PassedOver]);
    assert!(matches!(made, Fallback::PassedOver), "{made:?}");
}

#[test]
fn amd_root_optimizations_stay_off_for_non_amd() {
    assert!(!super::constants_first(false));
    assert!(!super::deny_unused_stages(false));
}

#[test]
fn denied_stages_deny_absent_graphics_stages_and_keep_geometry() {
    use windows::Win32::Graphics::Direct3D12::*;

    let always_denied = D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS;

    let vs_ps = super::denied_stages(&[D3D12_SHADER_VISIBILITY_VERTEX, D3D12_SHADER_VISIBILITY_PIXEL]);
    assert_eq!(
        vs_ps,
        always_denied | D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS
    );
    assert_eq!(vs_ps & D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);

    let ms_ps = super::denied_stages(&[D3D12_SHADER_VISIBILITY_MESH, D3D12_SHADER_VISIBILITY_PIXEL]);
    assert_eq!(
        ms_ps,
        always_denied | D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS
    );

    let vs_only = super::denied_stages(&[D3D12_SHADER_VISIBILITY_VERTEX]);
    assert_eq!(
        vs_only,
        always_denied
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS
    );

    let ms_only = super::denied_stages(&[D3D12_SHADER_VISIBILITY_MESH]);
    assert_eq!(
        ms_only,
        always_denied
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS
    );
}

#[test]
fn root_cost_counts_constants_tables_and_views_per_stage() {
    use windows::Win32::Graphics::Direct3D12::*;

    let range = D3D12_DESCRIPTOR_RANGE1 {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
        OffsetInDescriptorsFromTableStart: 0,
    };
    let params = [
        // 4 dwords for VS
        super::user_data_param(4, D3D12_SHADER_VISIBILITY_VERTEX),
        // 2 dwords (root SRV) for VS
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_VERTEX,
        },
        // 6 dwords for PS
        super::user_data_param(6, D3D12_SHADER_VISIBILITY_PIXEL),
        // 1 dword (descriptor table) for PS
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
        },
        // 2 dwords (root CBV) visible to ALL
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 1,
                    RegisterSpace: 0,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    // Total = 4 + 2 + 6 + 1 + 2 = 15.
    // Max stage = ALL (2) + max(VS=6, PS=7) = 9.
    assert_eq!(super::root_cost(&params), (15, 9));
}

#[test]
fn user_data_param_targets_user_data_space_b0_with_stage_visibility() {
    use windows::Win32::Graphics::Direct3D12::*;

    let p = super::user_data_param(8, D3D12_SHADER_VISIBILITY_PIXEL);
    assert_eq!(p.ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
    assert_eq!(p.ShaderVisibility, D3D12_SHADER_VISIBILITY_PIXEL);
    // SAFETY: `ParameterType` is `32BIT_CONSTANTS`.
    let c = unsafe { p.Anonymous.Constants };
    assert_eq!(c.ShaderRegister, 0);
    assert_eq!(c.RegisterSpace, larp_shader::emit::USER_DATA_SPACE);
    assert_eq!(c.Num32BitValues, 8);
}

#[test]
fn hoisted_user_data_takes_the_first_root_indices_in_stage_order() {
    use windows::Win32::Graphics::Direct3D12::*;

    let mut params = Vec::new();
    let at = super::hoist_user_data(
        &mut params,
        &[(4, D3D12_SHADER_VISIBILITY_VERTEX), (0, D3D12_SHADER_VISIBILITY_PIXEL), (6, D3D12_SHADER_VISIBILITY_PIXEL)],
    );
    assert_eq!(at, [Some((0, 4)), None, Some((1, 6))]);
    assert_eq!(params.len(), 2);
    for (p, (dwords, visibility)) in params.iter().zip([(4, D3D12_SHADER_VISIBILITY_VERTEX), (6, D3D12_SHADER_VISIBILITY_PIXEL)]) {
        assert_eq!(p.ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
        assert_eq!(p.ShaderVisibility, visibility);
        // SAFETY: `ParameterType` is `32BIT_CONSTANTS`.
        assert_eq!(unsafe { p.Anonymous.Constants.Num32BitValues }, dwords);
    }
}

#[test]
fn root_descriptor_flags_marks_only_read_only_layer_srvs_static_and_serializes() {
    use windows::Win32::Graphics::Direct3D12::*;

    // Provably read-only layer root SRVs (`SLOT_STRIDES`, `SLOT_SHIFTS`) get
    // DATA_STATIC_WHILE_SET_AT_EXECUTE.
    for slot in [
        larp_shader::emit::SLOT_STRIDES,
        larp_shader::emit::SLOT_SHIFTS,
    ] {
        assert_eq!(
            super::root_descriptor_flags(D3D12_ROOT_PARAMETER_TYPE_SRV, slot),
            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
        );
    }
    // Title root CBVs stay DATA_VOLATILE (256B-aligned CBVs can bind GPU-owned
    // mutable `shadow.buffer` memory across cached `Sent` bindings).
    for slot in [0u8, 1, 7, 15] {
        assert_eq!(
            super::root_descriptor_flags(D3D12_ROOT_PARAMETER_TYPE_CBV, slot),
            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
        );
    }
    // `SLOT_MEMORY` (concurrently mutated shared CPU directory), title root SRVs,
    // and RTAS root SRVs stay DATA_VOLATILE.
    for slot in [
        0u8,
        3,
        larp_shader::emit::SLOT_MEMORY,
        larp_shader::emit::sites::SLOT_RTAS,
        larp_shader::emit::sites::SLOT_RTAS + 1,
    ] {
        assert_eq!(
            super::root_descriptor_flags(D3D12_ROOT_PARAMETER_TYPE_SRV, slot),
            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
        );
    }
    // All UAVs stay DATA_VOLATILE (never static), even if a UAV ever shared a
    // numeric slot with `SLOT_STRIDES` or `SLOT_SHIFTS`.
    for slot in [
        0u8,
        larp_shader::emit::SLOT_STRIDES,
        larp_shader::emit::SLOT_SHIFTS,
        larp_shader::emit::SLOT_FAULTS,
        larp_shader::emit::sites::SLOT_RT_COUNTS,
        crate::rt::SLOT_POOL,
    ] {
        assert_eq!(
            super::root_descriptor_flags(D3D12_ROOT_PARAMETER_TYPE_UAV, slot),
            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
        );
    }

    // Verify D3D12SerializeVersionedRootSignature accepts a combined root signature
    // containing static layer SRVs, volatile CBV, volatile title/memory SRV, and volatile UAV.
    let params = [
        (D3D12_ROOT_PARAMETER_TYPE_CBV, 0u8),
        (D3D12_ROOT_PARAMETER_TYPE_SRV, larp_shader::emit::SLOT_STRIDES),
        (D3D12_ROOT_PARAMETER_TYPE_SRV, larp_shader::emit::SLOT_SHIFTS),
        (D3D12_ROOT_PARAMETER_TYPE_SRV, larp_shader::emit::SLOT_MEMORY),
        (D3D12_ROOT_PARAMETER_TYPE_SRV, 1u8),
        (D3D12_ROOT_PARAMETER_TYPE_UAV, larp_shader::emit::SLOT_FAULTS),
    ]
    .map(|(kind, slot)| D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: u32::from(slot),
                RegisterSpace: 1,
                Flags: super::root_descriptor_flags(kind, slot),
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    });
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
                ..Default::default()
            },
        },
    };
    let mut blob = None;
    let mut err = None;
    // SAFETY: valid versioned root signature description on stack.
    let res = unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut err)) };
    assert!(res.is_ok(), "root signature serialization failed: {res:?}");
    assert!(blob.is_some());
}

#[test]
fn vrs_deferred_lighting_whitelist_enforces_exact_hash_and_rt_invariants() {
    use super::{VRS_DEFERRED_LIGHTING_PS, vrs_flags_from_ps};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    let make_deflit = || {
        let mut g = GraphicsState::default();
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        g.depth.DepthEnable = false.into();
        g.depth.StencilEnable = false.into();
        g.depth_format = DXGI_FORMAT_UNKNOWN;
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        g.targets.RTFormats[1] = DXGI_FORMAT_R32_UINT;
        g.samples.Count = 1;
        assert!(g.screen_pass(), "DefLit draws are screen passes");
        g
    };

    let base = make_deflit();
    for hash in VRS_DEFERRED_LIGHTING_PS {
        let f = vrs_flags_from_ps(&base, Some(hash), false, false);
        assert!(f.deferred, "audited DefLit PS {hash} must set vrs_deferred");
        assert!(f.pso_unsafe, "pso_unsafe remains true for screen_pass + uint RT1");
        assert!(!f.opaque);
        assert!(!f.zprepass_opaque);
    }

    // Unlisted or missing PS hash fails.
    assert!(!vrs_flags_from_ps(&base, Some("6318f66900000000"), false, false).deferred);
    assert!(!vrs_flags_from_ps(&base, None, false, false).deferred);

    // ps_unsafe / quad_or_mask fail.
    assert!(!vrs_flags_from_ps(&base, Some("e5a6ec7657990b89"), true, false).deferred);
    assert!(!vrs_flags_from_ps(&base, Some("e5a6ec7657990b89"), false, true).deferred);

    // MSAA fails.
    let mut msaa = make_deflit();
    msaa.samples.Count = 2;
    assert!(!vrs_flags_from_ps(&msaa, Some("e5a6ec7657990b89"), false, false).deferred);

    // n != 2 fails.
    let mut one_rt = make_deflit();
    one_rt.targets.NumRenderTargets = 1;
    assert!(!vrs_flags_from_ps(&one_rt, Some("e5a6ec7657990b89"), false, false).deferred);
    let mut three_rt = make_deflit();
    three_rt.targets.NumRenderTargets = 3;
    three_rt.targets.RTFormats[2] = DXGI_FORMAT_R16G16B16A16_FLOAT;
    assert!(!vrs_flags_from_ps(&three_rt, Some("e5a6ec7657990b89"), false, false).deferred);

    // Integer RT0 fails.
    let mut int_rt0 = make_deflit();
    int_rt0.targets.RTFormats[0] = DXGI_FORMAT_R32_UINT;
    assert!(!vrs_flags_from_ps(&int_rt0, Some("e5a6ec7657990b89"), false, false).deferred);
}

#[test]
fn vrs_zprepass_opaque_separates_depth_equal_gbuf_from_post_blended_and_unsafe() {
    use super::vrs_flags_from_ps;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    let make_zprepass = || {
        let mut g = state_with(&[[0, 6, 0, 0, PER_VERTEX, 0]]);
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        g.depth.DepthEnable = true.into();
        g.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        g.depth.DepthFunc = D3D12_COMPARISON_FUNC_EQUAL;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;
        g.targets.NumRenderTargets = 5;
        for i in 0..5 {
            g.targets.RTFormats[i] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        }
        g.samples.Count = 1;
        g
    };

    let base = make_zprepass();
    let f = vrs_flags_from_ps(&base, Some("6695d7f500000000"), false, false);
    assert!(f.zprepass_opaque);
    assert!(!f.pso_unsafe);
    assert!(!f.opaque, "opaque requires depth_write=true");
    assert!(!f.deferred);

    // DepthFunc == ALWAYS fails.
    let mut always = make_zprepass();
    always.depth.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    assert!(!vrs_flags_from_ps(&always, Some("6695d7f500000000"), false, false).zprepass_opaque);

    // Blended fails (stays 1x1).
    let mut blended = make_zprepass();
    blended.blend.RenderTarget[0].BlendEnable = true.into();
    let fb = vrs_flags_from_ps(&blended, Some("6695d7f500000000"), false, false);
    assert!(!fb.zprepass_opaque);
    assert!(!fb.opaque);

    // Depth write goes to `vrs_opaque`, not `vrs_zprepass_opaque`.
    let mut depth_write = make_zprepass();
    depth_write.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    let fo = vrs_flags_from_ps(&depth_write, Some("6695d7f500000000"), false, false);
    assert!(fo.opaque);
    assert!(!fo.zprepass_opaque);

    // Unlisted screen pass (e.g. post-FX / UI) fails.
    let mut post = GraphicsState::default();
    post.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    post.depth.DepthEnable = false.into();
    post.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
    post.depth.StencilEnable = false.into();
    post.targets.NumRenderTargets = 1;
    post.targets.RTFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
    let fp = vrs_flags_from_ps(&post, Some("6318f66900000000"), false, false);
    assert!(fp.pso_unsafe);
    assert!(!fp.zprepass_opaque);
    assert!(!fp.deferred);

    // KILL / ps_unsafe fails.
    let fk = vrs_flags_from_ps(&base, Some("b375650500000000"), true, false);
    assert!(fk.pso_unsafe);
    assert!(!fk.zprepass_opaque);

    // MSAA fails.
    let mut msaa = make_zprepass();
    msaa.samples.Count = 4;
    assert!(!vrs_flags_from_ps(&msaa, Some("6695d7f500000000"), false, false).zprepass_opaque);
}
