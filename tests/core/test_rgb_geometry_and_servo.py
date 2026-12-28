"""Synthetic calibrated images and a moving wrist driven through the public runtime."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from poliact.contracts import Action, Camera, FrameRef, NeedObservation, Observation, SkillStatus
from poliact.control import (
    descend_until_contact,
    grasp_rgb_target,
    horizontal_insert_and_retreat,
    linear_pull_push,
    place_rgb_target,
    safe_transit_move,
    tilt_pour_cycle,
    wrist_ibvs_align,
    wrist_parallax_localize,
    wrist_pixel_to_world_delta,
)
from poliact.perception import (
    connected_color_blobs,
    diff_change_mask,
    intersect_horizontal_plane,
    intersect_plane,
    match_patch_ncc,
    pixel_ray,
    pixel_rays,
    project_points,
    reprojection_error,
    segment_hsv_mask,
    triangulate_point,
    triangulate_rays,
    triangulate_views_robust,
)
from poliact.runtime import EpisodeContext, SandboxRobotIO, load_observation, save_observation


K = np.array([[240.0, 7.0, 128.0], [0.0, 250.0, 96.0], [0.0, 0.0, 1.0]])
RGB = np.zeros((192, 256, 3), np.uint8)


def _transform(xyz, rpy):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    t[:3, 3] = xyz
    return t


def _camera(xyz=(0, 0, 0.8), rpy=(np.pi, 0, 0)):
    return Camera(RGB, intrinsics=K, camera_to_world=_transform(xyz, rpy))


def test_optional_depth_and_required_calibration():
    cam = _camera()
    assert cam.depth_m is None and not cam.has_depth
    depth = np.full((*RGB.shape[:2], 1), 0.8)
    rgbd = Camera(RGB, depth, K, cam.camera_to_world)
    assert rgbd.has_depth and rgbd.depth_m.shape == RGB.shape[:2]
    for rgb, d, k, t in [
        (RGB[:, :, 0], None, K, np.eye(4)),
        (RGB.astype(float), None, K, np.eye(4)),
        (RGB, depth[:-1], K, np.eye(4)),
        (RGB, None, K.ravel(), np.eye(4)),
        (RGB, None, np.zeros((3, 3)), np.eye(4)),
        (RGB, None, np.full((3, 3), np.nan), np.eye(4)),
        (RGB, None, K, np.eye(4).ravel()),
        (RGB, None, K, np.diag([-1, 1, 1, 1])),
        (RGB, None, K, np.diag([2, 0.5, 1, 1])),
        (RGB, None, K, np.diag([1, 1, 1, 2])),
        (RGB, None, K, np.diag([1, 1, np.inf, 1])),
    ]:
        with pytest.raises(ValueError):
            Camera(rgb, d, k, t)
    with pytest.raises(TypeError):
        Camera(RGB)


def test_robot_state_and_delta_action_contracts():
    ref = FrameRef("synthetic", 0, "execution", 0, 0.0, 0)
    obs = Observation(ref, {}, np.zeros(6), np.zeros(7), np.zeros(2))
    for n in (1, 6, 7, 9):
        assert replace(obs, joints=np.zeros(n)).joints.shape == (n,)
    for invalid in ([], [np.nan], [[0.0]]):
        with pytest.raises(ValueError):
            replace(obs, joints=invalid)
    for grip in (-1, 0, 1):
        assert Action("osc_delta", np.r_[np.zeros(6), grip], "move").values[-1] == grip
    for invalid in (np.zeros(6), np.zeros(8), [np.inf] * 7, [0] * 6 + [1.01], [0] * 6 + [-1.01]):
        with pytest.raises(ValueError):
            Action("osc_delta", invalid, "move")


def test_bridge_mixed_camera_packet_and_non_pickle_roundtrip(tmp_path):
    calibration = {"intrinsics": K.tolist(), "camera_to_world": np.eye(4).tolist()}
    desc = {
        "cameras": {"front": calibration, "wrist": calibration, "side": calibration, "raw": {}},
        "eef_state": np.zeros(6),
        "joint_state": np.arange(9),
        "gripper_state": [0.04, 0.04],
        "extra": {"sequence": 4},
    }
    arrays = {
        "front_rgb": RGB,
        "wrist_rgb": RGB,
        "wrist_depth_m": np.empty(0),
        "side_rgb": RGB,
        "side_depth_m": np.ones(RGB.shape[:2]),
    }
    io = SandboxRobotIO(SimpleNamespace(load_frame=lambda _: arrays), {"frames": [desc]})
    obs = io.observe()
    desc["extra"].clear()
    path = tmp_path / "obs.npz"
    save_observation(obs, path)
    for frame in (obs, load_observation(path)):
        assert frame.extra == {"sequence": 4}
        np.testing.assert_array_equal(frame.joints, np.arange(9))
        assert set(frame.cameras) == {"front", "wrist", "side"}
        assert frame.cameras["front"].depth_m is None
        assert not frame.cameras["wrist"].has_depth
        assert frame.cameras["side"].has_depth
        np.testing.assert_array_equal(frame.cameras["side"].depth_m, arrays["side_depth_m"])


def test_ray_plane_projection_roundtrip():
    cam = _camera((0.12, -0.09, 0.9), (2.93, -0.14, 0.54))
    uv = np.array([[128, 96], [21.3, 142.6], [241.0, 1.25]])
    origin, dirs = pixel_rays(cam, uv)
    np.testing.assert_allclose(origin, cam.camera_to_world[:3, 3])
    np.testing.assert_allclose(dirs[0], cam.camera_to_world[:3, 2], atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1, atol=1e-12)
    pts = []
    for pixel, d in zip(uv, dirs):
        o, ray = pixel_ray(cam, *pixel)
        np.testing.assert_allclose([o, ray], [origin, d], atol=1e-12)
        xyz = intersect_horizontal_plane(cam, *pixel, 0.12)
        assert abs(xyz[2] - 0.12) < 1e-12
        assert reprojection_error(cam, xyz, pixel) < 1e-9
        pts.append(xyz)
    for camera in (cam, replace(cam, depth_m=np.ones(RGB.shape[:2]))):
        projected, z = project_points(camera, pts)
        np.testing.assert_allclose(projected, uv, rtol=0, atol=1e-9)
        np.testing.assert_allclose(z, (np.array(pts) - origin) @ cam.camera_to_world[:3, 2])
    assert intersect_horizontal_plane(cam, 128, 96, 1.2) is None
    for d in ([0, 1, 0], [-1, 0, 0], [1e6, 0, 0]):
        assert intersect_plane([0] * 3, d, [1, 0, 0], [1, 0, 0]) is None
    np.testing.assert_allclose(intersect_plane([0] * 3, [1, 1, 0], [2, 0, 0], [1, 1, 0]), [1, 1, 0])


@pytest.mark.parametrize("views", [2, 3])
@pytest.mark.parametrize("noisy", [False, True])
def test_triangulation_with_metric_and_pixel_residuals(views, noisy):
    cameras = [
        _camera((-0.16, 0, 0.75)),
        _camera((0.18, 0, 0.8), (np.pi, 0.06, -0.12)),
        _camera((0, -0.2, 0.85), (np.pi, 0, 0.22)),
    ][:views]
    point = np.array([0.03, -0.01, 0.08])
    uv = np.array([project_points(c, point)[0][0] for c in cameras])
    if noisy:
        uv += np.array([[0.18, -0.21], [-0.15, 0.25], [0.17, 0.14]])[:views]
    origins, rays = map(np.array, zip(*(pixel_ray(c, *p) for c, p in zip(cameras, uv))))
    xyz, rms = triangulate_rays(origins, rays * np.arange(1, views + 1)[:, None])
    estimate, residual, pixels = triangulate_point(cameras, uv)
    np.testing.assert_allclose(estimate, xyz, atol=1e-12)
    assert np.linalg.norm(estimate - point) < (0.003 if noisy else 1e-9)
    distances = np.linalg.norm(np.cross(xyz - origins, rays), axis=1)
    assert rms == pytest.approx(np.sqrt(np.mean(distances**2)), abs=1e-12)
    assert residual == pytest.approx(rms, abs=1e-12)
    errors = [np.linalg.norm(project_points(c, xyz)[0][0] - p) for c, p in zip(cameras, uv)]
    assert pixels == pytest.approx(np.mean(errors), abs=1e-12)
    if noisy:
        assert 0 < rms < 0.002 and 0 < pixels < 0.5
    else:
        assert rms < 1e-9 and pixels < 1e-9


def test_robust_triangulation_two_view_gates():
    cameras = [_camera((-0.16, 0, 0.8)), _camera((0.16, 0, 0.8))]
    point = np.array([0.02, -0.01, 0.08])
    uv = np.array([project_points(cam, point)[0][0] for cam in cameras])
    xyz, rms, mean, inliers = triangulate_views_robust(cameras, uv)
    np.testing.assert_allclose(xyz, point, atol=1e-10)
    assert rms < 1e-10 and mean < 1e-10 and inliers == [0, 1]
    with pytest.raises(ValueError, match="parallax"):
        triangulate_views_robust(cameras, [(128, 96), (126, 96)])
    with pytest.raises(ValueError, match="reprojection"):
        triangulate_views_robust(cameras, uv + [[0, 0], [0, 40]])
    with pytest.raises(ValueError):
        triangulate_views_robust(cameras, uv[::-1])
    for kwargs in ({"max_reproj_px": 0}, {"max_reproj_px": np.inf},
                   {"min_parallax_deg": -1}, {"min_parallax_deg": np.nan}):
        with pytest.raises(ValueError):
            triangulate_views_robust(cameras, uv, **kwargs)
    for cams, pixels in ((cameras[:1], uv[:1]), (cameras, uv[:1])):
        with pytest.raises(ValueError):
            triangulate_views_robust(cams, pixels)


@pytest.mark.parametrize("views,outliers", [(3, [1]), (4, [0]), (5, [1, 3])])
def test_robust_triangulation_excludes_distractor_rays(views, outliers):
    point = np.array([0.02, -0.02, 0.08])
    distractor = np.array([-0.06, 0.13, 0.12])
    cameras = [_camera((x, 0, 0.8)) for x in np.linspace(-0.2, 0.2, views)]
    uv = [project_points(c, distractor if i in outliers else point)[0][0] for i, c in enumerate(cameras)]
    xyz, rms, mean, inliers = triangulate_views_robust(cameras, uv)
    assert inliers == [i for i in range(views) if i not in outliers]
    assert np.linalg.norm(xyz - point) < 1e-4
    assert rms < 1e-10 and mean < 1e-10


def test_robust_triangulation_requires_consistent_well_separated_rays():
    cameras = [_camera((x, 0, 0.8)) for x in (-0.15, 0, 0.15)]
    for uv in ([(128, 96)] * 3, [(178, 35), (128, 96), (78, 157)]):
        with pytest.raises(ValueError):
            triangulate_views_robust(cameras, uv)


def test_robust_triangulation_refits_all_noisy_inliers():
    cameras = [_camera((x, 0, 0.8)) for x in (-0.15, 0, 0.15)]
    uv = [(178, 97), (128, 95), (78, 98)]
    xyz, rms, mean, inliers = triangulate_views_robust(cameras, uv)
    joint, joint_rms, joint_mean = triangulate_point(cameras, uv)
    assert inliers == [0, 1, 2]
    np.testing.assert_allclose(xyz, joint, atol=1e-12)
    assert (rms, mean) == pytest.approx((joint_rms, joint_mean))


def test_joint_fit_rejects_one_excessive_residual_despite_low_mean():
    cameras = [_camera((x, 0, 0.8)) for x in (-0.15, 0, 0.15)]
    uv = [(178, 86), (128, 86), (78, 100)]
    xyz, _, mean = triangulate_point(cameras, uv)
    assert mean < 8 < reprojection_error(cameras[-1], xyz, uv[-1])
    with pytest.raises(ValueError, match="reprojection"):
        triangulate_views_robust(cameras, uv)


def test_triangulation_respects_forward_ray_endpoints():
    # The extended lines intersect behind the first camera, at (-1, 0, 0).
    xyz, rms = triangulate_rays([[0, 0, 0], [-1, 1, 0]], [[1, 0, 0], [0, -1, 0]])
    np.testing.assert_allclose(xyz, [-0.5, 0, 0], atol=1e-12)
    assert rms == pytest.approx(0.5)


def test_degenerate_triangulation():
    with pytest.raises(ValueError):
        triangulate_rays([[0, 0, 0]], [[0, 0, 1]])
    with pytest.raises(ValueError):
        triangulate_point([_camera(), _camera()], [(128, 96)])
    for d in ([0, 0, 1], [0, 0, -1], [1e-8, 0, 1], [0, 0, 0]):
        with pytest.raises(ValueError):
            triangulate_rays([[0, 0, 0], [1, 0, 0]], [[0, 0, 1], d])


def test_hue_wrap_cleanup_roi_and_sorted_components():
    hsv = np.zeros((60, 80, 3), np.uint8)
    hsv[4:14, 8:20] = (178, 255, 220)
    hsv[25:45, 30:60] = (3, 200, 205)
    hsv[10:20, 60:70] = (60, 180, 240)
    hsv[48, 5] = (0, 255, 255)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    red = ((170, 10), (150, 255), (100, 255))
    mask = segment_hsv_mask(rgb, *red)
    assert mask.dtype == bool and mask.sum() == 720 and not mask[48, 5]
    blobs = connected_color_blobs(mask)
    assert [b["area_px"] for b in blobs] == [600, 120]
    assert blobs[0]["bbox_xyxy"] == (30, 25, 60, 45)
    assert blobs[0]["centroid_uv"] == (44.5, 34.5)
    np.testing.assert_array_equal(blobs[1]["mask"], segment_hsv_mask(rgb, *red, roi=(0, 0, 25, 20)))
    assert len(connected_color_blobs(mask, min_area_px=121)) == 1
    assert len(connected_color_blobs(mask, max_blobs=1)) == 1
    green = segment_hsv_mask(rgb, (55, 65), (150, 255), (100, 255), morph_kernel=1)
    assert green.sum() == 100 and green[14, 65]


def test_lab_change_and_patch_matching_with_roi():
    before = np.full((96, 128, 3), 100, np.uint8)
    after = before + 24
    after[30:52, 54:82] = [20, 210, 60]
    after[2:14, 3:20] = [220, 40, 60]
    roi = (35, 20, 106, 80)
    mask = diff_change_mask(before, after, roi=roi)
    assert mask.dtype == bool and mask[40, 65] and not mask[5, 9] and not mask[68, 92]
    assert diff_change_mask(before, after, blur_ksize=1).sum() == 22 * 28 + 12 * 17
    patch = np.random.default_rng(9).integers(0, 256, (12, 18, 3), dtype=np.uint8)
    after[3:15, 2:20] = after[35:47, 52:70] = patch
    match = match_patch_ncc(after, patch, roi=roi)
    assert match["score"] > 0.999 and match["center_uv"] == (61, 41)
    assert match["bbox_xyxy"] == (52, 35, 70, 47)
    with pytest.raises(ValueError):
        match_patch_ncc(after, patch, roi=(10, 10, 12, 12))


class _Wrist:
    """An ideal pose actuator with a hard contact stop and a rigidly mounted camera."""

    def __init__(self, contact_z=-np.inf, closed_width=0.015):
        self.tcp = np.array([0.0, 0.0, 0.22, np.pi, 0.0, 0.45])
        self.finger = 0.04
        self.contact_z = contact_z
        self.closed_width = closed_width
        self.commands = []

    def packet(self):
        calibration = {"intrinsics": K, "camera_to_world": _transform(self.tcp[:3], self.tcp[3:])}
        return {"frames": [{
            "control_step": len(self.commands),
            "eef_state": self.tcp,
            "joint_state": np.zeros(6),
            "gripper_state": [self.finger, self.finger],
            "cameras": {"wrist": calibration},
        }]}

    def load_frame(self, desc):
        return {"wrist_rgb": RGB}

    def step(self, action):
        self.commands.append(action)
        self.tcp = np.array(action[:6])
        self.tcp[2] = max(self.contact_z, self.tcp[2])
        if action[6]:
            self.finger = self.closed_width if action[6] < 0 else 0.04
        return self.packet()

    def context(self):
        return EpisodeContext.from_sandbox(self, self.packet())


class _PositionDeadbandWrist(_Wrist):
    deadband_m = 0.004

    def step(self, action):
        delta = np.asarray(action[:3]) - self.tcp[:3]
        distance = np.linalg.norm(delta)
        xyz = self.tcp[:3]
        if distance > self.deadband_m:
            xyz = xyz + delta * (1 - self.deadband_m / distance)
        return super().step([*xyz, *action[3:]])


def _detector(point):
    def detect(obs):
        return tuple(project_points(obs.cameras["wrist"], point)[0][0])

    return detect


def test_safe_transit_moves_in_three_stages():
    wrist = _Wrist()
    ctx = wrist.context()
    start = ctx.current.tcp.copy()
    target = [0.1, 0.0, 0.15]
    result = safe_transit_move(ctx, target, clearance_z_m=0.30, gripper=-1)
    assert result.verified and result.reason == "transit_completed"
    assert result.steps_used == len(wrist.commands) and result.data["pose_delta_m"] < 1e-9
    path = np.vstack([start, np.array(wrist.commands)[:, :6]])
    moving_x = np.flatnonzero(np.diff(path[:, 0]) > 1e-9)
    np.testing.assert_allclose(path[moving_x[0]:moving_x[-1] + 2, 2], 0.30)
    assert np.all(np.diff(path[:moving_x[0] + 1, 2]) > 0)
    assert np.all(np.diff(path[moving_x[-1] + 1:, 2]) < 0)
    np.testing.assert_allclose(path[-1, :3], target)
    assert all(command[-1] == -1 for command in wrist.commands)


def test_safe_transit_compensates_for_vertical_position_deadband():
    wrist = _PositionDeadbandWrist()
    ctx = wrist.context()
    result = safe_transit_move(ctx, [0.1, 0, 0.15], clearance_z_m=0.30)
    assert result.verified and result.data["pose_delta_m"] <= 0.008
    path = np.asarray(wrist.commands)
    first_lateral = np.flatnonzero(path[:, 0] > 0)[0]
    assert path[first_lateral - 1, 2] >= 0.30


@pytest.mark.parametrize("blocked", [1, 2, 3])
def test_safe_transit_returns_partial_progress_on_interruption(monkeypatch, blocked):
    wrist = _Wrist()
    ctx = wrist.context()
    ctx.held = {"state": "verified"}
    move = ctx.move
    calls = []

    def interrupted(xyz, *args, **kwargs):
        calls.append(xyz)
        if len(calls) == blocked:
            raise NeedObservation("unreachable")
        return move(xyz, *args, **kwargs)

    monkeypatch.setattr(ctx, "move", interrupted)
    target = [0.1, 0, 0.1]
    result = safe_transit_move(ctx, target, clearance_z_m=0.32)
    assert result.status == SkillStatus.RECOVERABLE_FAILURE and result.reason == "transit_interrupted"
    assert result.steps_used == len(wrist.commands) and len(calls) == blocked
    assert result.data["error"] == "unreachable" and ctx.held == {"state": "verified"}
    assert result.data["pose_delta_m"] == pytest.approx(np.linalg.norm(ctx.current.tcp[:3] - target))


def test_wrist_parallax_skips_blocked_view_and_rejects_distractor(monkeypatch):
    wrist = _Wrist()
    ctx = wrist.context()
    point = np.array([0.01, -0.005, 0.01])
    front = ctx.current.cameras["front"] = _camera((0, 0.18, 0.8))
    move = ctx.move
    seen = []

    def limited(xyz, *args, **kwargs):
        if xyz[1] > 0:
            raise NeedObservation("offset blocked")
        return move(xyz, *args, **kwargs)

    def detect(obs):
        seen.append(obs.tcp[:3])
        np.testing.assert_allclose(wrist.commands[-2:], [np.r_[obs.tcp, 1]] * 2)
        return (220, 20) if obs.tcp[0] > 0 else _detector(point)(obs)

    monkeypatch.setattr(ctx, "move", limited)
    result = wrist_parallax_localize(
        ctx, detect, offsets_xy_m=[(0, 0), (0.06, 0), (0, 0.1), (-0.06, 0)],
        include_front_uv=tuple(project_points(front, point)[0][0]),
    )
    assert result.verified and result.reason == "parallax_localized"
    assert result.steps_used == len(wrist.commands)
    np.testing.assert_allclose(seen, [[0, 0, 0.22], [0.06, 0, 0.22], [-0.06, 0, 0.22]], atol=1e-10)
    assert result.data["num_views"] == 4 and result.data["inliers"] == [0, 1, 3]
    assert result.data["rms_m"] < 1e-10 and result.data["reproj_px"] < 1e-9
    np.testing.assert_allclose(result.data["xyz"], point, atol=1e-9)


def test_wrist_parallax_missing_and_parallel_views():
    ctx = _Wrist().context()
    pixels = iter([None, (np.nan, 0), (128, 96)])
    missing = wrist_parallax_localize(ctx, lambda obs: next(pixels), settle_ticks=0)
    assert missing.status == SkillStatus.RECOVERABLE_FAILURE and missing.reason == "insufficient_views"
    assert missing.data["num_views"] == 1
    parallel = wrist_parallax_localize(ctx, lambda obs: (128, 96))
    assert parallel.status == SkillStatus.RECOVERABLE_FAILURE and parallel.reason == "triangulation_rejected"
    assert parallel.data["num_views"] == 3 and parallel.data["detail"]
    for options in ({"offsets_xy_m": []}, {"settle_ticks": -1}):
        with pytest.raises(ValueError):
            wrist_parallax_localize(ctx, lambda obs: None, **options)


def test_moving_wrist_calibrated_delta_and_servo():
    wrist = _Wrist()
    ctx = wrist.context()
    initial = ctx.current.tcp.copy()
    camera = ctx.current.cameras["wrist"]
    point = np.array([0.075, -0.043, 0.0])
    detect = _detector(point)
    du, dv = np.array(detect(ctx.current)) - K[:2, 2]
    delta = wrist_pixel_to_world_delta(camera, du, dv, 0.22)
    np.testing.assert_allclose(delta, [*point[:2], 0], atol=1e-12)
    result = wrist_ibvs_align(ctx, detect, tol_px=1.9, max_step_xy_m=0.02)
    assert result.verified and result.steps_used == len(wrist.commands)
    assert np.linalg.norm(np.array(detect(ctx.current)) - K[:2, 2]) < 2
    path = np.vstack([initial, np.array(wrist.commands)[:, :6]])
    lengths = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
    assert lengths.max() == pytest.approx(0.02)
    assert (path[:, 2:] == initial[2:]).all()


def test_servo_last_step_and_unobserved_target():
    wrist = _Wrist()
    ctx = wrist.context()
    missing = wrist_ibvs_align(ctx, lambda _: None)
    assert missing.status == SkillStatus.NEEDS_OBSERVATION and not wrist.commands
    detect = _detector([0.012, 0.006, 0.0])
    assert not wrist_ibvs_align(ctx, detect, max_iters=0, tol_px=1).verified
    result = wrist_ibvs_align(ctx, detect, target_uv=(124, 99), max_iters=1, gain=1, tol_px=0.01)
    assert result.verified and result.steps_used == 1
    np.testing.assert_allclose(detect(ctx.current), [124, 99], atol=1e-10)


@pytest.mark.parametrize("stop, reason", [(-np.inf, "floor_reached"), (0.1, "contact_stall")])
def test_guarded_descent(stop, reason):
    wrist = _Wrist(contact_z=stop)
    ctx = wrist.context()
    result = descend_until_contact(ctx, 0.035, step_z_m=0.02, stall_count=3)
    assert result.verified and result.reason == reason
    assert ctx.current.tcp[2] == pytest.approx(max(stop, 0.035))
    heights = np.array(wrist.commands)[:, 2]
    assert (heights >= 0.035).all() and (np.diff(heights) <= 1e-12).all()
    if stop > 0.035:
        assert np.count_nonzero(heights < stop - 1e-9) == 3
    else:
        assert descend_until_contact(ctx, 0.035).steps_used == 0


def test_small_successful_steps_do_not_count_as_stalls():
    ctx = _Wrist().context()
    result = descend_until_contact(ctx, 0.21, step_z_m=0.001)
    assert result.verified and result.reason == "floor_reached" and result.steps_used == 10


def test_no_premature_grasp_on_descent_or_alignment_failure():
    wrist = _Wrist()
    ctx = wrist.context()
    limit = descend_until_contact(ctx, 0.0, max_steps=1)
    assert limit.status == SkillStatus.RECOVERABLE_FAILURE and limit.steps_used == 1
    result = grasp_rgb_target(ctx, [0.05, 0, 0], detect_uv_fn=lambda _: None)
    assert result.status == SkillStatus.NEEDS_OBSERVATION and ctx.held is None
    assert result.steps_used == len(wrist.commands) - 1
    assert all(cmd[-1] == 1 for cmd in wrist.commands)


def test_unproven_grasp_reopens_and_allows_retry():
    wrist = _Wrist(closed_width=0.0)
    ctx = wrist.context()
    failed = grasp_rgb_target(ctx, [0, 0, 0])
    assert failed.status == SkillStatus.RECOVERABLE_FAILURE and failed.reason == "grasp_not_proven"
    assert failed.steps_used == len(wrist.commands)
    assert wrist.commands[-7][-1] == -1 and all(cmd[-1] == 1 for cmd in wrist.commands[-6:])
    assert ctx.held is None and wrist.finger == 0.04
    wrist.closed_width = 0.015
    retry = grasp_rgb_target(ctx, [0, 0, 0])
    assert retry.verified and ctx.held["state"] == "verified"
    assert failed.steps_used + retry.steps_used == len(wrist.commands)


@pytest.mark.parametrize("failure", ["empty", "descent", "lift", "alignment"])
def test_grasp_yaw_retry_recovers_at_clearance(monkeypatch, failure):
    wrist = _Wrist()
    ctx = wrist.context()
    act = ctx.act
    snapshots = []

    def constrained(command, *args, **kwargs):
        if failure == "descent" and command[2] < 0.15 and abs(command[5]) < 0.1:
            raise NeedObservation("blocked descent")
        if failure == "lift" and len(snapshots) == 1 and command[-1] == -1 and command[2] > ctx.current.tcp[2]:
            raise NeedObservation("blocked lift")
        return act(command, *args, **kwargs)

    def detect(obs):
        snapshots.append((len(wrist.commands), obs.tcp[5], ctx.held, wrist.finger))
        if len(snapshots) == 1 and failure == "alignment":
            return None
        wrist.closed_width = 0.0 if len(snapshots) == 1 and failure == "empty" else 0.015
        return (128, 96)

    monkeypatch.setattr(ctx, "act", constrained)
    result = grasp_rgb_target(ctx, [0.1, 0, 0.02], detect_uv_fn=detect,
                              yaw_candidates=[0.0, 1.57], safe_transit_z_m=0.30)
    assert result.verified and ctx.held["state"] == "verified"
    assert result.data["attempts"] == 2 and result.data["tried_yaws"] == [0.0, 1.57]
    assert result.steps_used == len(wrist.commands)
    assert [s[1] for s in snapshots] == pytest.approx([0.0, 1.57], abs=0.08)
    assert snapshots[1][2:] == (None, 0.04)
    path = np.asarray(wrist.commands)
    first, second = (s[0] for s in snapshots)
    assert path[:first, 2][np.flatnonzero(path[:first, 0] > 0)[0]] >= 0.30
    between = path[first:second]
    assert between[between[:, -1] == 1, 2].max() >= 0.30 - 1e-12


def test_grasp_yaws_exhausted_and_single_yaw_exception(monkeypatch):
    wrist = _Wrist()
    ctx = wrist.context()
    with pytest.raises(ValueError):
        grasp_rgb_target(ctx, [0, 0, 0], yaw_candidates=[])
    failed = grasp_rgb_target(ctx, [0, 0, 0], detect_uv_fn=lambda _: None,
                              yaw_candidates=[0.0, 1.57], safe_transit_z_m=0.3)
    assert failed.status == SkillStatus.RECOVERABLE_FAILURE and failed.reason == "target_not_visible"
    assert failed.data == {"attempts": 2, "tried_yaws": [0.0, 1.57]}
    assert failed.steps_used == len(wrist.commands) and ctx.held is None
    assert ctx.current.tcp[2] >= 0.3

    def blocked(*args, **kwargs):
        raise NeedObservation("unreachable")

    monkeypatch.setattr(ctx, "move", blocked)
    with pytest.raises(NeedObservation, match="unreachable"):
        grasp_rgb_target(ctx, [0.1, 0, 0])
    interrupted = grasp_rgb_target(ctx, [0.1, 0, 0], yaw_candidates=[0.0, 1.57], safe_transit_z_m=0.4)
    assert interrupted.status == SkillStatus.RECOVERABLE_FAILURE and interrupted.steps_used == 12
    assert interrupted.data["attempts"] == 2 and ctx.held is None


def test_grasp_and_place_retain_aligned_xy_and_verify_gripper():
    wrist = _Wrist()
    ctx = wrist.context()
    pick, place = np.array([0.045, 0.016, 0.03]), np.array([-0.06, 0.04, 0.05])
    options = {"tol_px": 0.5, "gain": 1.0}
    result = grasp_rgb_target(
        ctx, [0.03, 0.02, 0], grasp_z_m=pick[2], detect_uv_fn=_detector(pick),
        close_ticks=5, ibvs_kwargs={**options, "depth_est_m": 0.14},
    )
    assert result.verified and ctx.held["state"] == "verified"
    assert result.steps_used == len(wrist.commands)
    np.testing.assert_allclose(ctx.current.tcp[:3], pick + [0, 0, 0.18], atol=1e-9)
    grasp = np.array(wrist.commands)
    closed = grasp[grasp[:, -1] == -1]
    np.testing.assert_allclose(closed[:5, :3], np.tile(pick, (5, 1)), atol=1e-9)
    result = place_rgb_target(
        ctx, [-0.075, 0.035, 0.0], place_z_m=place[2], detect_uv_fn=_detector(place),
        open_ticks=4, ibvs_kwargs={**options, "depth_est_m": 0.16},
    )
    assert result.verified and ctx.held is None
    released = np.array(wrist.commands[len(grasp):])
    assert result.steps_used == len(released)
    opened = released[released[:, -1] == 1]
    np.testing.assert_allclose(opened[:4, :3], np.tile(place, (4, 1)), atol=1e-9)
    np.testing.assert_allclose(ctx.current.tcp[:3], place + [0, 0, 0.18], atol=1e-9)


def test_place_tolerates_position_deadband_at_hover_and_release():
    wrist = _PositionDeadbandWrist()
    result = place_rgb_target(wrist.context(), [0.05, 0, 0.05], open_ticks=1)
    assert result.verified
    release = next(command for command in wrist.commands if command[-1] == 1)
    assert abs(release[0] - 0.05) < 0.006
    assert 0.05 < release[2] < 0.056


def test_guarded_place_transits_above_hover_and_stops_on_contact():
    wrist = _Wrist(contact_z=0.08)
    ctx = wrist.context()
    ctx.held = {"state": "verified"}
    hover = []

    def detect(obs):
        hover.append(obs.tcp[:3])
        return (128, 96)

    result = place_rgb_target(ctx, [0.1, 0, 0.02], detect_uv_fn=detect, transit_z_m=0.30,
                              guarded_descent=True, descent_step_z_m=0.02, stall_count=2)
    assert result.verified and ctx.held is None and result.steps_used == len(wrist.commands)
    np.testing.assert_allclose(hover, [[0.1, 0, 0.18]], atol=1e-9)
    commands = np.asarray(wrist.commands)
    lateral = np.flatnonzero(np.diff(commands[:, 0]) > 0)
    assert (commands[lateral, 2] >= 0.30).all()
    closed = commands[commands[:, -1] == -1]
    np.testing.assert_allclose(closed[-2:, 2], 0.06)
    assert np.count_nonzero(closed[:, 2] < 0.08 - 1e-9) == 2
    np.testing.assert_allclose(commands[commands[:, -1] == 1][0, :3], [0.1, 0, 0.08])


def test_guarded_place_descent_limit_keeps_grip():
    wrist = _Wrist()
    ctx = wrist.context()
    ctx.held = {"state": "verified"}
    result = place_rgb_target(ctx, [0.1, 0, 0], guarded_descent=True, descent_step_z_m=0.001)
    assert result.status == SkillStatus.RECOVERABLE_FAILURE and result.reason == "descent_limit"
    assert result.steps_used == len(wrist.commands) and ctx.held["state"] == "verified"
    assert all(cmd[-1] == -1 for cmd in wrist.commands)


def test_insert_stops_at_contact_and_retreats_under_low_ceiling(monkeypatch):
    wrist = _Wrist()
    ctx = wrist.context()
    ctx.held = {"state": "verified"}
    act = ctx.act
    stalls, lifts = [], []

    def constrained(command):
        if command[2] > 0.22:
            lifts.append(command)
            raise NeedObservation("ceiling")
        if command[0] > 0.06 + 1e-9:
            stalls.append(command)
            command = np.r_[0.06, command[1:]]
        return act(command)

    monkeypatch.setattr(ctx, "act", constrained)
    result = horizontal_insert_and_retreat(ctx, [0.02, 0, 0.22], [3, 0, 0], 0.1,
                                           step_m=0.01, open_ticks=4)
    assert result.verified and result.reason == "insert_and_retreat_completed"
    assert result.steps_used == len(wrist.commands) and len(stalls) == 3 and len(lifts) == 1
    assert result.data == pytest.approx(dict(advance_m=0.04, retreat_m=0.08, finger_m=0.04))
    assert ctx.held is None and wrist.finger == 0.04
    path = np.asarray(wrist.commands)
    np.testing.assert_allclose(path[:, 1], 0)
    np.testing.assert_allclose(path[:, 2], 0.22)
    opened = path[path[:, -1] == 1]
    np.testing.assert_allclose(opened[:4, 0], 0.06)
    np.testing.assert_allclose(np.diff(opened[3:, 0]), -0.01)


def test_insert_failed_release_retains_held_state():
    class Jammed(_Wrist):
        def step(self, action):
            return super().step([*action[:6], -1])

    wrist = Jammed(closed_width=0)
    ctx = wrist.context()
    ctx.held = {"state": "verified"}
    result = horizontal_insert_and_retreat(ctx, ctx.current.tcp[:3], [0, -2, 0], 0.05)
    assert result.status == SkillStatus.RECOVERABLE_FAILURE and result.reason == "release_fingers_not_open"
    assert result.data == pytest.approx(dict(advance_m=0.05, finger_m=0.0))
    assert ctx.held is not None and result.steps_used == len(wrist.commands)
    np.testing.assert_allclose(ctx.current.tcp[:3], [0.0, -0.05, 0.22])


@pytest.mark.parametrize("blocked", ["entry", "retreat", "stall"])
def test_insert_and_retreat_blocked(monkeypatch, blocked):
    wrist = _Wrist()
    ctx = wrist.context()
    ctx.held = {"state": "verified"}
    act = ctx.act

    def constrained(command):
        if blocked == "entry":
            raise NeedObservation("entry blocked")
        if command[0] < ctx.current.tcp[0]:
            if blocked == "retreat":
                raise NeedObservation("return blocked")
            command = np.r_[ctx.current.tcp, 1]
        return act(command)

    monkeypatch.setattr(ctx, "act", constrained)
    result = horizontal_insert_and_retreat(ctx, [0.02, 0, 0.22], [1, 0, 0], 0.045, retreat_dist_m=0.06)
    assert result.status == SkillStatus.RECOVERABLE_FAILURE and result.steps_used == len(wrist.commands)
    if blocked == "entry":
        assert result.reason == "entry_unreachable" and ctx.held is not None
    else:
        assert result.reason == "retreat_stalled" and ctx.held is None
        assert result.data["retreat_m"] == 0 and result.data["advance_m"] == pytest.approx(0.045)


def test_insert_validates_motion_limits_before_moving():
    wrist = _Wrist()
    ctx = wrist.context()
    for kwargs in ({"insert_dist_m": 0}, {"step_m": 0}, {"open_ticks": -1},
                   {"micro_lift_m": -0.01}, {"stall_count": 0}, {"insert_axis_world": [0, 0, 0]}):
        options = dict(insert_dist_m=0.05, insert_axis_world=[1, 0, 0])
        with pytest.raises(ValueError):
            horizontal_insert_and_retreat(ctx, [0.1, 0, 0.22], **{**options, **kwargs})
    assert not wrist.commands


@pytest.mark.parametrize("axis, tilt", [("x", 1.05), ("y", -0.65), ("x", 0.05)])
def test_pour_geodesic_bounds_and_exact_pauses(axis, tilt):
    wrist = _Wrist()
    wrist.tcp[3:] = [2.85, 0.21, -0.74]
    initial = wrist.tcp.copy()
    ctx = wrist.context()
    result = tilt_pour_cycle(
        ctx, tilt_rad=tilt, tilt_axis=axis, max_rot_step_rad=0.1,
        num_pours=3, hold_tilt_ticks=4, upright_hold_ticks=7,
    )
    assert result.verified and result.steps_used == len(wrist.commands)
    commands = np.array(wrist.commands)
    assert (commands[:, :3] == initial[:3]).all() and (commands[:, -1] == -1).all()
    upright = Rotation.from_euler("xyz", initial[3:])
    rotations = Rotation.from_euler("xyz", commands[:, 3:6])
    angles = (upright.inv() * rotations).magnitude()
    assert angles.max() >= abs(tilt) - 1e-12
    assert (rotations[1:] * rotations[:-1].inv()).magnitude().max() <= 0.1 + 1e-12
    steps = int(np.ceil(abs(tilt) / 0.1))
    arc = np.linspace(0, abs(tilt), steps + 1)
    cycle = np.r_[arc[1:], [abs(tilt)] * 4, arc[-2::-1], np.zeros(7)]
    np.testing.assert_allclose(angles, np.tile(cycle, 3), atol=1e-12)
    peak = upright * Rotation.from_euler(axis, tilt)
    for i in range(3):
        assert (peak.inv() * rotations[i * len(cycle) + steps - 1]).magnitude() < 1e-12
        end = (i + 1) * len(cycle)
        assert (commands[end - 8:end, :6] == initial).all()
    np.testing.assert_array_equal(ctx.current.tcp, initial)


@pytest.mark.parametrize("pose_options, verified", [({}, True), ({"pose_tol_rad": 0.04}, False)])
def test_pour_holds_commanded_endpoints_under_orientation_lag(pose_options, verified):
    class LaggedWrist(_Wrist):
        def step(self, action):
            super().step(action)
            requested = Rotation.from_euler("xyz", action[3:6])
            self.tcp[3:] = (requested * Rotation.from_euler("x", -0.06)).as_euler("xyz")
            return self.packet()

    wrist = LaggedWrist()
    ctx = wrist.context()
    start = ctx.current.tcp.copy()
    result = tilt_pour_cycle(
        ctx, tilt_rad=0.3, hold_tilt_ticks=2, upright_hold_ticks=3, num_pours=1, **pose_options,
    )
    assert result.verified == verified and result.steps_used == 11
    commands = np.asarray(wrist.commands)
    np.testing.assert_array_equal(commands[2:5], np.tile(commands[2], (3, 1)))
    np.testing.assert_array_equal(commands[-4:], np.tile(np.r_[start, -1], (4, 1)))
    if not verified:
        assert result.data["tilt_error_rad"] == pytest.approx(0.06)
        assert result.data["upright_error_rad"] == pytest.approx(0.06)


def test_blocked_tilt_does_not_verify_or_repeat_a_pour():
    class BlockedWrist(_Wrist):
        def step(self, action):
            return super().step([*action[:3], *self.tcp[3:], action[-1]])

    ctx = BlockedWrist().context()
    initial = ctx.current.tcp.copy()
    result = tilt_pour_cycle(ctx, tilt_rad=0.25, hold_tilt_ticks=1, upright_hold_ticks=2)
    assert result.status == SkillStatus.RECOVERABLE_FAILURE
    assert result.data["tilt_error_rad"] == pytest.approx(0.25)
    assert result.steps_used == 3 + 1 + 3 + 2
    np.testing.assert_array_equal(ctx.current.tcp, initial)


@pytest.mark.parametrize("distance, options", [(0.112, {}), (-0.073, {}), (0.0005, {"tolerance_m": 0.0001})])
def test_linear_motion_along_normalized_world_axis(distance, options):
    wrist = _Wrist()
    ctx = wrist.context()
    start = wrist.tcp[:3].copy()
    axis = np.array([3.0, -4.0, 2.0])
    result = linear_pull_push(ctx, start, axis, distance, step_m=0.015, settle_ticks=4, **options)
    path = np.array(wrist.commands)[:, :3] - start
    assert result.verified and result.steps_used == len(path)
    direction = axis / np.linalg.norm(axis)
    travel = path @ direction
    np.testing.assert_allclose(path, travel[:, None] * direction, atol=1e-12)
    increments = np.diff(np.r_[0.0, travel]) * np.sign(distance)
    assert (increments >= -1e-12).all() and increments.max() <= 0.015 + 1e-12
    np.testing.assert_allclose(travel[-5:], distance, atol=1e-12)
    with pytest.raises(ValueError):
        linear_pull_push(ctx, start, [0, 0, 0], 0.1)


def test_linear_motion_accepts_default_tolerance_with_position_deadband():
    wrist = _PositionDeadbandWrist()
    wrist.deadband_m = 0.007
    ctx = wrist.context()
    result = linear_pull_push(ctx, ctx.current.tcp[:3], [1, 0, 0], 0.06)
    assert result.verified
    assert ctx.current.tcp[0] == pytest.approx(0.053)
