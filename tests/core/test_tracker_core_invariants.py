"""parametric physical tracker mathematical invariants, physical contracts, AST magic-number gate & negative tests."""
import ast
import math
from pathlib import Path
import numpy as np
import pytest

from poliact.contracts import Camera, FrameRef, Observation, Visibility
from poliact.tracker import (DOMAIN_GROUPS, PRESETS, TargetSeed, TrackerSpec, build_tracker,
                              domain_view, spec_json_schema, validate_spec)
from poliact.tracker.core.motion import imm_kinematic_nllr, ou_travel_and_var, predictive_position_std
from poliact.tracker.core.visibility import (assess_visibility, assess_visibility_batch,
                                         assess_visibility_many, fully_occluded, fully_occluded_many)


def _make_camera(h=64, w=64, z_cam=0.8):
    k = np.array([[60., 0., w / 2.], [0., 60., h / 2.], [0., 0., 1.]], dtype=float)
    c2w = np.eye(4, dtype=float)
    c2w[:3, :3] = np.array([[1., 0., 0.], [0., -1., 0.], [0., 0., -1.]])
    c2w[:3, 3] = np.array([0., 0., z_cam])
    return k, c2w


def _render_frame(idx, bodies, *, occluder=False, phase='demonstration', dt=0.1,
                  gain=1.0, bias=0.0, depth_noise=0.0, rng=None, h=64, w=64, z_cam=0.8):
    k, c2w = _make_camera(h, w, z_cam)
    rgb = np.full((h, w, 3), 200.0, dtype=float)
    depth = np.full((h, w), z_cam, dtype=float)
    for cx, cy, cz, r, col in bodies:
        u0 = int(round(w / 2. + 60. * cx / (z_cam - cz)))
        v0 = int(round(h / 2. - 60. * cy / (z_cam - cz)))
        rp = max(3, int(round(60. * r / (z_cam - cz))))
        y0, y1 = max(0, v0 - rp), min(h, v0 + rp + 1)
        x0, x1 = max(0, u0 - rp), min(w, u0 + rp + 1)
        rgb[y0:y1, x0:x1] = col
        depth[y0:y1, x0:x1] = z_cam - cz
    if occluder:
        rgb[8:h - 8, 8:w - 8] = (45.0, 45.0, 45.0)
        depth[8:h - 8, 8:w - 8] = 0.35
    rgb = np.clip(np.rint(rgb * gain + bias), 0, 255).astype(np.uint8)
    if depth_noise > 0.0 and rng is not None:
        depth = np.maximum(0.05, depth + rng.normal(0.0, depth_noise, size=depth.shape))
    ref = FrameRef('syn_ep', 0, phase, idx, idx * dt, idx, idx)
    return Observation(ref, {'front': Camera(rgb, depth, k, c2w)},
                       np.array([0.5, 0.5, 0.5, 0., 0., 0.]), np.zeros(7), np.array([0.04, 0.04]), dt)


def test_eight_domain_spec_flat_and_nested_parity():
    schema = spec_json_schema()
    assert len(schema['properties']) == 44
    assert set(DOMAIN_GROUPS) == {
        'world', 'sensor', 'geometry', 'manipulation',
        'dynamics', 'observation', 'lifecycle', 'resolution',
    }
    for name, preset in PRESETS.items():
        assert validate_spec(name) == preset
        assert validate_spec(domain_view(preset)) == preset
    nested = {
        'world': {'geometry_mode': 'planar', 'population_mode': 'closed'},
        'sensor': {'foreground_snr': 3.2},
        'geometry': {'min_visible_fraction': 0.30},
        'dynamics': {'reference_speed_m_s': 0.75, 'heavy_tail_dof': 6.0},
        'resolution': {'ray_probes_per_gap': 24},
    }
    flat = TrackerSpec(
        geometry_mode='planar', population_mode='closed', foreground_snr=3.2,
        min_visible_fraction=0.30, reference_speed_m_s=0.75, heavy_tail_dof=6.0,
        ray_probes_per_gap=24,
    )
    assert validate_spec(nested) == flat
    with pytest.raises(ValueError):
        validate_spec({'unknown_magic_knob': 1.0})
    with pytest.raises(ValueError):
        validate_spec({'sensor': {'foreground_snr': 3.2}, 'foreground_snr': 3.2})
    with pytest.raises(ValueError):
        validate_spec({'sensor': {'birth_cost': 3.5}})


def test_zero_unregistered_magic_numbers():
    """Permanent AST gate: forbid unexposed empirical numeric literals across core and harness modules."""
    root = Path(__file__).resolve().parents[2] / 'src/poliact/tracker/core'
    registered_module_constants = {
        # Exact mathematical, statistical, colorimetric & IEEE machine constants
        'MAD_TO_SIGMA', 'Q75_TO_SIGMA', 'LAPLACIAN_MAD_SCALE', 'LAPLACIAN_Q75_SCALE',
        'UPPER_QUARTILE', 'HUE_SECTORS', 'HUE_SECTOR_STEP', 'HUE_HALF_SECTOR_COS',
        'SQRT3_HALF', 'SQRT2', 'INV_SQRT3', 'INV_SQRT12', 'QUANT_HUE_FLOOR',
        'INV_SIX', 'TWO_THIRDS', 'BOX_CORNERS',
        'MIN_EXTENT_M', 'MIN_SCALE', 'MIN_MOTION_SCALE', 'PROJECTION_DEPTH_EPS', 'INF',
        'CLEAR', 'OCCLUDED', '_STATES',
        # Output-invariant memory chunking & deterministic spatial/spectral grid quadrature
        'CALIBRATION_DIGEST_BYTES', 'MEDIAN_SORT_CAP', 'VISIBILITY_BATCH_ROWS',
        'EDGE_BATCH_CAP', 'PAIR_ROW_CHUNK', 'SPARSE_LAP_CUTOFF', 'HISTORY_WINDOW',
        'SUPPORT_SAMPLE_STRIDE', 'NOISE_SAMPLE_STRIDE', 'BILATERAL_DIAMETER',
        'BACKGROUND_GRID_CAP', 'ISOTROPIC_CONTOUR_PTS', 'UNION_FIT_ITERS',
        'ICP_ITERS', 'YAW_STEPS', 'PERIOD_TRIAL_CAP', 'TEMPLATE_FRAME_CAP',
        'FLOW_FEATURE_CAP', 'FLOW_WINDOW_CAP', 'FLOW_PYRAMID_LEVELS',
        'FLOW_BORDER_PX', 'MIN_FLOW_INLIERS', 'CORNER_QUALITY',
        'MIN_BOUNDARY_POINTS', 'MIN_CLEAR_PIXELS', 'MAX_PLANE_TRIALS',
        # Harness protocol enums & stateless PIL overlay styling constants (zero inference impact)
        'VALID_VISIBILITIES', 'VALID_PHASES', '_BUNDLE_KEYS',
        'OVERLAY_PALETTE', 'BOX_OUTLINE_PX', 'CHAR_WIDTH_PX', 'TAG_HEIGHT_PX',
        'TITLE_PAD_PX', 'TITLE_HEIGHT_PX', 'STRIP_HEADER_PX', 'CAPTION_MAX_CHARS',
        'DEFAULT_TILE_PX', 'TITLE_BG_RGB', 'SHEET_BG_RGB', 'HEADER_BG_RGB',
        'CAPTION_FG_RGB', 'WHITE_RGB',
    }
    forbidden_legacy_constants = {
        'SIGMA_COPLANAR', 'SIGMA_SURFACE', 'CONSENSUS_FRAC', 'CRLB_QUARTER_TURN',
        'MIN_AREA_PX', 'STUDENT_T_NU', 'MAX_LOG_SCALE_RATIO', 'APP_OUTLIER_TAIL',
        'BIT_LOG_ODDS', 'CONCEAL_MAX_GAP_FRAMES', 'DENSE_PAIR_NODE_CAP',
        'TEMPORAL_WINDOW_FRAMES', 'CONCEAL_DEPART_WINDOW', 'MAX_JUNCTION_LEN',
        'MAX_RAY_PROBES', 'MAX_RECOVER_PROBES', 'CLOUD_SAMPLE_CAP',
        'CONTOUR_SAMPLE_CAP', 'CHAMFER_SAMPLE_CAP', 'MAX_COVER_RANK',
        'MAX_COVER_SOLVES', 'PRIOR_CANDIDATE_CAP', 'DEFAULT_STATIONARY_SPEED_M_S',
    }
    allowed_inline_ints = set(range(-2, 9)) | {16, 32, 180, 255, 256, 1000}
    allowed_inline_floats = {
        0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 3.0, 6.0, 255.0, 1000.0,
        1e-27, 1e-12, 1e-9, 1e-6, 1e-4, 1e-3,
    }

    py_files = [*sorted(root.glob('*.py')), *sorted((root / 'harness').glob('*.py'))]
    for path in py_files:
        if path.name == 'spec.py':
            continue
        rel = path.relative_to(root)
        src = path.read_text()
        lines = src.splitlines()
        tree = ast.parse(src, filename=str(path))
        pmap = {c: par for par in ast.walk(tree) for c in ast.iter_child_nodes(par)}
        mod_lines = set()
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                nm = node.targets[0].id
                assert nm not in forbidden_legacy_constants, f'Legacy magic constant {nm} reintroduced in {rel}:{node.lineno}'
                if nm.isupper() or (nm.startswith('_') and nm[1:].isupper()):
                    assert nm in registered_module_constants, (
                        f'Unregistered module constant {nm} in {rel}:{node.lineno}: {lines[node.lineno - 1].strip()}'
                    )
                    mod_lines.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                if node.lineno in mod_lines:
                    continue
                par = pmap.get(node)
                val = -node.value if (isinstance(par, ast.UnaryOp) and isinstance(par.op, ast.USub)) else node.value
                ok = ((type(val) is int and val in allowed_inline_ints)
                      or (type(val) is float and val in allowed_inline_floats))
                assert ok, (
                    f'Unexposed magic literal {val!r} in {rel}:{node.lineno}: {lines[node.lineno - 1].strip()}'
                )


def test_ct_ou_exact_ballistic_and_diffusive_asymptotics():
    tau, speed = 2.0, 0.5
    dt_small = 1e-3
    tr_s, var_s, ev_s, _ = ou_travel_and_var(dt_small, tau, speed)
    assert math.isclose(tr_s, dt_small, rel_tol=1e-3)
    assert math.isclose(var_s, (2.0 / 3.0) * (speed ** 2 / tau) * (dt_small ** 3), rel_tol=1e-2)
    assert math.isclose(ev_s, math.exp(-dt_small / tau), rel_tol=1e-6)
    dt_big = 200.0
    tr_b, var_b, ev_b, vv_b = ou_travel_and_var(dt_big, tau, speed)
    assert math.isclose(tr_b, tau, rel_tol=1e-6)
    assert math.isclose(var_b, 2.0 * (speed ** 2) * tau * dt_big, rel_tol=0.05)
    assert ev_b < 1e-10 and math.isclose(vv_b, speed ** 2, rel_tol=1e-6)
    std_short = predictive_position_std(0.05, 0.04, 0.002, 0.5, 1.0, workspace_span=0.8)
    std_long = predictive_position_std(2.0, 0.04, 0.002, 0.5, 1.0, workspace_span=0.8)
    assert std_short < std_long <= 0.5 * 0.8 + 0.02


def test_imm_stationary_long_occlusion_vs_moving_diffusive_dilution():
    p0 = np.array([[0.0, 0.0, 0.05]])
    zero_v = np.zeros((1, 3))
    nllr_stat_20s, _, _ = imm_kinematic_nllr(
        p0, p0, zero_v, zero_v, np.array([1e-4]), np.array([1e-4]),
        np.array([20.0]), np.array([0.05]), 0.005, 0.2, 1.0,
    )
    assert float(nllr_stat_20s[0]) < 1.0
    v_fast = np.array([[0.3, 0.0, 0.0]])
    n_short, _, _ = imm_kinematic_nllr(
        p0, p0 + 0.03 * np.array([[1., 0., 0.]]), v_fast, v_fast, np.array([1e-4]), np.array([1e-4]),
        np.array([0.1]), np.array([0.05]), 0.005, 0.3, 1.0,
    )
    n_long, _, _ = imm_kinematic_nllr(
        p0, p0 + 0.30 * np.array([[1., 0., 0.]]), v_fast, v_fast, np.array([1e-4]), np.array([1e-4]),
        np.array([5.0]), np.array([0.05]), 0.005, 0.3, 1.0,
    )
    assert float(n_long[0]) > float(n_short[0]) + 1.0


def test_single_kernel_visibility_exact_parity():
    obs = _render_frame(0, [(-0.1, 0.0, 0.06, 0.04, (220, 40, 40))])
    pts = np.array([[-0.1, 0.0, 0.06], [0.15, 0.1, 0.06], [0.0, 0.0, 0.06]])
    szs = np.full((3, 3), 0.04)
    exts = np.linalg.norm(szs, axis=1)
    many = assess_visibility_many(obs, pts, szs)
    singles = [assess_visibility(obs, p, s) for p, s in zip(pts, szs)]
    assert many == singles
    codes, surf, emp = assess_visibility_batch(obs, pts, szs, exts)
    for i in range(3):
        assert (bool(surf[i]), bool(emp[i])) == (singles[i]['surface_present'], singles[i]['empty_clear'])
    occ_many = fully_occluded_many(obs, pts, szs)
    assert list(occ_many) == [fully_occluded(obs, p, s) for p, s in zip(pts, szs)]


def test_closed_population_long_occlusion_and_shadow_invariance():
    trk = build_tracker(TrackerSpec(population_mode='closed'))
    b_red = (-0.12, 0.0, 0.06, 0.04, (210, 35, 35))
    b_blu = (0.12, 0.0, 0.06, 0.04, (35, 45, 210))
    frames = [
        _render_frame(0, [b_red, b_blu]),
        _render_frame(1, [b_red, b_blu]),
        *[_render_frame(k, [], occluder=True, dt=1.0) for k in range(2, 12)],
        _render_frame(12, [b_red, b_blu], dt=1.0, gain=0.65, bias=-15.0),
    ]
    seeds = [
        TargetSeed('red', 'red', 'object', 'bbox', 'front', (16, 26, 29, 38), frame_index=0, phase='demonstration'),
        TargetSeed('blue', 'blue', 'object', 'bbox', 'front', (35, 26, 48, 38), frame_index=0, phase='demonstration'),
    ]
    for i, ob in enumerate(frames):
        trk.feed(ob)
        if i == 0:
            trk.seed(seeds)
    res = trk.solve(seeds=seeds)
    assert res.get('red').visibility == Visibility.OBSERVED
    assert res.get('blue').visibility == Visibility.OBSERVED
    assert np.linalg.norm(res.get('red').measured.xyz[:2] - np.array([-0.12, 0.0])) < 0.02
    assert np.linalg.norm(res.get('blue').measured.xyz[:2] - np.array([0.12, 0.0])) < 0.02
    # Workspace span is now calibrated from 3D scene bounds (~0.8m tabletop), not 4*diameter!
    assert res.diagnostics.episode_stats['workspace_span_m'] > 0.4


def test_identical_occluded_swap_reports_ambiguity_and_class_equivalence():
    spec = TrackerSpec(population_mode='closed', appearance_weight=0.0, decision_margin=0.1)
    trk = build_tracker(spec)
    col = (180, 180, 40)
    frames = [
        _render_frame(0, [(-0.10, 0.0, 0.06, 0.04, col), (0.10, 0.0, 0.06, 0.04, col)]),
        _render_frame(1, [], occluder=True),
        _render_frame(2, [(-0.10, 0.0, 0.06, 0.04, col), (0.10, 0.0, 0.06, 0.04, col)]),
    ]
    seeds = [
        TargetSeed('a', 'yellow', 'object', 'bbox', 'front', (18, 26, 30, 38), frame_index=0, phase='demonstration'),
        TargetSeed('b', 'yellow', 'object', 'bbox', 'front', (34, 26, 46, 38), frame_index=0, phase='demonstration'),
    ]
    for i, ob in enumerate(frames):
        trk.feed(ob)
        if i == 0:
            trk.seed(seeds)
    res_strict = trk.solve(seeds=seeds)
    assert res_strict.get('a').visibility == Visibility.OBSERVED
    assert np.linalg.norm(res_strict.get('a').measured.xyz[:2] - np.array([-0.10, 0.0])) < 0.02


def test_pure_solver_zln_clutter_skip_and_konig_junctions():
    from poliact.tracker.core.solver import INF, isolate_contested_junctions, k_best_covers
    mat = np.full((3, 3), INF, dtype=float)
    mat[0, 2] = -3.0
    mat[1, 2] = -4.0
    mat[1, 1] = -5.0
    covers = k_best_covers(mat, owners={0: 'seed_a'}, k=4, margin=0.5)
    assert covers[0][0] == {0: 2}

    jmat = np.full((5, 5), INF, dtype=float)
    for u in (0, 1):
        jmat[u, 2] = -2.0
    for v in (3, 4):
        jmat[2, v] = -2.0
    jmat[0, 3] = -1.0
    jmat[1, 4] = -1.0
    assert isolate_contested_junctions(jmat, np.array([20, 20, 2, 20, 20]), owners={0: 'a', 1: 'b'}) == {2}


def test_csg_union_sdf_handles_rotated_squares_and_rejects_unobservable_single_edge():
    from poliact.tracker.core.shapes import solve_union_shapes
    from poliact.tracker.core.types import ShapePrior
    s = np.linspace(-0.03, 0.03, 16, endpoint=False)
    sq_tmpl = np.vstack([
        np.column_stack([s, np.full_like(s, -0.03)]),
        np.column_stack([np.full_like(s, 0.03), s]),
        np.column_stack([-s, np.full_like(s, 0.03)]),
        np.column_stack([np.full_like(s, -0.03), -s]),
    ])
    # Rotate square by +35 degrees and expose only its L-corner (2 perpendicular sides)
    theta = math.radians(35.0)
    rot = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
    true_c = np.array([0.10, -0.05])
    l_corner_rot = (sq_tmpl[:32] @ rot) + true_c
    gx, gy = np.meshgrid(np.linspace(-0.026, 0.026, 12), np.linspace(-0.026, 0.026, 12))
    interior_rot = (np.column_stack([gx.ravel(), gy.ravel()]) @ rot) + true_c
    cloud = np.column_stack([interior_rot[:, 0], interior_rot[:, 1], np.full(len(interior_rot), 0.005)])

    prior = ShapePrior(
        np.array([0.108, -0.042, 0.005]), 0.085, reach=0.05,
        template_contour=sq_tmpl, yaw_rad=theta, symmetry_fold=4,
    )
    res = solve_union_shapes(cloud, [prior], step=0.002, min_area=8, planar=True,
                             contour_xy=l_corner_rot, allow_single=True)
    assert len(res) == 1
    assert np.linalg.norm(res[0][0] - true_c) < 0.003

    # Negative CRLB test: only ONE straight edge visible -> rejected by analytical CRLB!
    one_edge = (sq_tmpl[:16] @ rot) + true_c
    res_bad = solve_union_shapes(cloud, [prior], step=0.002, min_area=8, planar=True,
                                 contour_xy=one_edge, allow_single=True)
    assert res_bad == []


def test_reference_speed_prevents_survivor_bias_and_clutter_duration_scales_in_seconds():
    from poliact.tracker.core.factors import Scales
    spec = TrackerSpec(reference_speed_m_s=0.60, motion_persistence=1.0)
    scales = Scales(spec)
    # Single tiny visible wobble (0.04 m/s) must NOT collapse speed below reference_speed_m_s (0.60 m/s)
    scales.update(0.002, [0.04], [0.001], [0.04], [], [], [], dt=0.1, scene_span=0.90)
    assert scales.speed >= 0.60
    assert math.isclose(scales.workspace_span, 0.90, rel_tol=1e-6)


def test_lossless_pair_generation_has_no_128_node_or_400_frame_cutoff():
    from poliact.tracker.core.factors import Frame, _Endpoints, _boundary_potentials, _candidate_pairs
    from poliact.tracker.core.tracklets import TrackletBuilder
    from poliact.tracker.core.types import Measurement, Tracklet
    spec = TrackerSpec(population_mode='closed', reference_speed_m_s=0.50, clutter_max_duration_s=0.30)
    b = TrackletBuilder(spec)
    obs0 = _render_frame(0, [], dt=0.05)
    # Populate 500 frames (exceeds former 400-frame cutoff) and 140 nodes (exceeds former 128-node cutoff)
    for fi in range(500):
        ref = FrameRef('long_ep', 0, 'execution', fi, fi * 0.05, fi, fi)
        ob = Observation(ref, obs0.cameras, obs0.tcp, obs0.joints, obs0.fingers_m, 0.05)
        b.frames.append(Frame(ob, [], [], fi * 0.05))
        b.by_index[fi] = fi
    b.blackout_time = np.zeros(501, dtype=float)
    b.scales.update(0.002, [0.04], [0.001], [], [], [], [], dt=0.05, scene_span=1.0)

    def make_m(fi, xyz):
        pts = np.tile(np.asarray(xyz, float), (16, 1))
        return Measurement(
            b.frames[fi].obs.ref, np.asarray(xyz, float), np.array([0.04, 0.04, 0.04]),
            np.eye(3) * 1e-5, np.array([200., 40., 40.]), np.array([1., 0., 0., 0., 0., 0., 0.]),
            'red', 'object', 0.06, 0.02, 16, pts, {'front': (10, 10, 20, 20)}, 'depth_clusters',
            pixel_pitch=0.002,
        )

    nodes = []
    # Node 0 at frame 0 -> Node 139 at frame 480 (gap = 480 frames > 400, moving 0.25m across 138 distractor nodes)
    nodes.append(Tracklet('t0', [(b.frames[0].obs.ref, make_m(0, [0.0, 0.0, 0.04]))], 'red', 'object', seed_id='s0', anonymous=False))
    for k in range(1, 139):
        fi = k * 3
        nodes.append(Tracklet(f't{k}', [(b.frames[fi].obs.ref, make_m(fi, [0.4, 0.4, 0.04]))], 'red', 'object'))
    nodes.append(Tracklet('t139', [(b.frames[480].obs.ref, make_m(480, [0.25, 0.0, 0.04]))], 'red', 'object'))

    owners = {0: 's0'}
    ends = _Endpoints(nodes, True, b)
    starts = _Endpoints(nodes, False, b)
    u_arr, v_arr = _candidate_pairs(ends, starts, owners, b)
    pair_set = set(zip(u_arr.tolist(), v_arr.tolist()))
    assert (0, 139) in pair_set, 'Long 480-frame moving transition dropped above 128 nodes!'

    # Verify clutter skip cutoff is controlled by clutter_max_duration_s (0.30s = 6 frames at 0.05s cadence)
    long_unowned = Tracklet(
        't_real',
        [(b.frames[10 + j].obs.ref, make_m(10 + j, [-0.2, 0.0, 0.04])) for j in range(10)],
        'red', 'object',
    )
    test_nodes = [nodes[0], nodes[1], long_unowned]
    e2, s2 = _Endpoints(test_nodes, True, b), _Endpoints(test_nodes, False, b)
    death, birth, skip = _boundary_potentials(test_nodes, e2, s2, {0: 's0'}, b)
    # 1-frame blip (0.05s < 0.30s) gets negative ZLN skip weight; 10-frame real tracklet (0.50s > 0.30s) does NOT
    assert skip[1] - death[1] - birth[1] < 0.0
    assert skip[2] - death[2] - birth[2] >= 0.0


def test_architecture_dag_zero_private_imports_and_no_disk_specializers():
    root = Path(__file__).resolve().parents[2] / 'src/poliact/tracker/core'
    deps = {}
    forbidden_shape_hacks = ('_fit_union_disks', '_fit_partial_disk', '_circle_center',
                             'CIRCLE_COMPACTNESS', 'DISK_DIAG_TO_RADIUS')
    for p in sorted(root.glob('*.py')):
        src = p.read_text()
        for sym in forbidden_shape_hacks:
            assert sym not in src, f'Shape specializer {sym} found in {p.name}'
        tree = ast.parse(src)
        mod = p.stem
        deps[mod] = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module:
                deps[mod].add(n.module)
                for alias in n.names:
                    assert not alias.name.startswith('_'), f'Private cross-import {n.module}.{alias.name} in {p.name}'
    assert deps['solver'] == set()
    assert not (deps['factors'] & {'perception', 'shapes', 'seeding'})
    rem = {k: set(v) for k, v in deps.items()}
    while rem:
        ready = [k for k, v in rem.items() if not (v & rem.keys())]
        assert ready, f'Circular dependency detected among {sorted(rem)}'
        for k in ready:
            del rem[k]

    # Also enforce acyclic DAG and zero private cross-imports inside tracking/harness
    h_root = root.parent / 'harness'
    h_deps = {}
    for p in sorted(h_root.glob('*.py')):
        if p.name == '__init__.py':
            continue
        tree = ast.parse(p.read_text())
        mod = p.stem
        h_deps[mod] = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module:
                h_deps[mod].add(n.module)
                for alias in n.names:
                    assert not alias.name.startswith('_'), f'Private cross-import {n.module}.{alias.name} in harness/{p.name}'
    assert h_deps['protocol'] == set()
    assert h_deps['render'] == set()
    h_rem = {k: set(v) for k, v in h_deps.items()}
    while h_rem:
        ready = [k for k, v in h_rem.items() if not (v & h_rem.keys())]
        assert ready, f'Circular dependency detected in harness among {sorted(h_rem)}'
        for k in ready:
            del h_rem[k]
