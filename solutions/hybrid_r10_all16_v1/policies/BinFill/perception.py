"""RGB-D geometric perception for BinFill: landmarks, cubes, held verification, and bounce checks."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy import ndimage

from poliact.contracts import NeedObservation, Observation
from poliact.perception import rim_geometry
from poliact.perception.geometry import backproject, depth_components
from poliact.perception.scene import Perception

CANONICAL_SAT_COLORS: tuple[str, ...] = (
    "red",
    "orange",
    "yellow",
    "green",
    "cyan",
    "blue",
    "purple",
)

# Linear-RGB hue edges (degrees) cleanly separating PBR sRGB-gamma orange (~30 deg linear)
# from yellow (~60 deg), red (~0 deg), green (~120 deg), cyan (~180 deg), blue (~240 deg), purple (~300 deg).
_LINEAR_HUE_EDGES_DEG: tuple[float, ...] = (16.0, 45.0, 85.0, 150.0, 210.0, 270.0, 335.0)
_GAMMA_LUT: np.ndarray = (np.arange(256, dtype=np.float32) / 255.0) ** 2.2


def estimate_illumination(obs: Observation) -> tuple[np.ndarray, float]:
    """Estimate live per-frame neutral white-balance gain (3,) and reference brightness V."""
    cam = obs.cameras.get("front") or next(iter(obs.cameras.values()))
    rgb = cam.rgb.astype(np.float32) / 255.0
    hi = rgb.max(axis=-1)
    lo = rgb.min(axis=-1)
    s_srgb = np.divide(hi - lo, np.maximum(hi, 1e-6))

    # Reference brightness from high-percentile pixels (robust to dark floors / bright speculars)
    v_ref = float(np.clip(np.percentile(hi, 95), 0.14, 1.0))

    # Estimate illuminant tint strictly from the least-chromatic illuminated scene pixels
    # (e.g., robot links, belt, button, gray backdrop) so colored tabletops do not bias WB!
    bright_neutral = (hi >= max(0.08, 0.25 * v_ref)) & (s_srgb < 0.34)
    if int(bright_neutral.sum()) >= 200:
        cand_s = s_srgb[bright_neutral]
        cut = float(np.percentile(cand_s, 35))
        neut = rgb[bright_neutral][cand_s <= max(cut, 0.08)]
        if len(neut) >= 50:
            med_ch = np.median(neut, axis=0)
            mean_ch = float(np.mean(med_ch))
            if mean_ch > 0.05:
                gain = np.clip(mean_ch / np.maximum(med_ch, 1e-4), 0.72, 1.38).astype(np.float32)
                # Normalize gain so overall luminance stays invariant
                gain /= float(np.mean(gain))
                return gain, v_ref

    return np.ones(3, dtype=np.float32), v_ref


def linear_hsv(
    rgb: np.ndarray,
    *,
    wb_gain: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert uint8/float RGB [0..255] to (H_lin_deg [0,360), S_srgb [0,1], V_srgb [0,1]).

    Uses linear-RGB for hue (cleanly separating gamma-shifted orange from yellow) while keeping
    perceptual sRGB saturation so slight white-balance tints do not amplify neutral grays into colors.
    """
    arr = np.asarray(rgb)
    if wb_gain is None and arr.dtype == np.uint8:
        lin = _GAMMA_LUT[arr]
        hi_s = arr.max(axis=-1).astype(np.float32) / 255.0
        lo_s = arr.min(axis=-1).astype(np.float32) / 255.0
    else:
        f = arr.astype(np.float32) / 255.0
        if wb_gain is not None:
            f = f * np.asarray(wb_gain, dtype=np.float32)
        f = np.clip(f, 0.0, 1.0)
        lin = f ** 2.2
        hi_s = f.max(axis=-1)
        lo_s = f.min(axis=-1)

    hi = lin.max(axis=-1)
    lo = lin.min(axis=-1)
    delta = hi - lo
    h = np.zeros_like(hi)
    nz = delta > 1e-6
    if nz.any():
        arg = lin.argmax(axis=-1)
        r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
        m0 = nz & (arg == 0)
        m1 = nz & (arg == 1)
        m2 = nz & (arg == 2)
        if m0.any():
            h[m0] = ((g[m0] - b[m0]) / delta[m0]) * 60.0
        if m1.any():
            h[m1] = (((b[m1] - r[m1]) / delta[m1]) + 2.0) * 60.0
        if m2.any():
            h[m2] = (((r[m2] - g[m2]) / delta[m2]) + 4.0) * 60.0
    h = np.mod(h, 360.0)
    s_srgb = np.divide(hi_s - lo_s, np.maximum(hi_s, 1e-6))
    return h, s_srgb, hi_s


def classify_rgb(
    rgb_triplet: Any,
    *,
    scene_v_ref: float = 0.7,
    wb_gain: np.ndarray | None = None,
) -> str:
    """Classify a single RGB triplet [0..255] into a canonical color name (illumination-adaptive)."""
    h, s, v = linear_hsv(np.asarray(rgb_triplet, dtype=np.float32).reshape(1, 3), wb_gain=wb_gain)
    hv, sv, vv = float(h[0]), float(s[0]), float(v[0])
    v_ref = max(0.14, float(scene_v_ref))
    min_sat_v = max(0.035, min(0.11, 0.14 * v_ref))
    if vv < min_sat_v:
        return "black"
    if sv < 0.28:
        if vv < max(0.05, 0.22 * v_ref):
            return "black"
        # Purely relative white threshold (no absolute 0.68 floor that breaks dim lighting!)
        return "white" if vv > 0.72 * v_ref else "gray"
    idx = int(np.digitize(hv, _LINEAR_HUE_EDGES_DEG)) % len(CANONICAL_SAT_COLORS)
    return CANONICAL_SAT_COLORS[idx]


def _fit_obb_xy(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit SO(2)-invariant oriented bounding box returning (center_xy, size_xy, axes_2x2)."""
    pts = np.asarray(xy, dtype=np.float32)
    if len(pts) < 3:
        c = pts.mean(axis=0).astype(float) if len(pts) else np.zeros(2, dtype=float)
        return c, np.array([0.01, 0.01], dtype=float), np.eye(2, dtype=float)
    rect = cv2.minAreaRect(pts)
    center = np.array(rect[0], dtype=float)
    size = np.maximum(np.array(rect[1], dtype=float), 1e-4)
    ang = float(np.deg2rad(rect[2]))
    axes = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]], dtype=float)
    return center, size, axes


def _obb_contains_points(
    xy: np.ndarray,
    center: np.ndarray,
    size: np.ndarray,
    axes: np.ndarray,
    margin_m: float = 0.0,
) -> Any:
    """Vectorized SO(2)-invariant OBB containment test for (N, 2) or (2,) points."""
    p = np.asarray(xy, dtype=float)
    single = p.ndim == 1
    if single:
        p = p[None, :]
    local = (p - center) @ axes.T
    half = size * 0.5 + float(margin_m)
    inside = (np.abs(local[:, 0]) <= half[0]) & (np.abs(local[:, 1]) <= half[1])
    return bool(inside[0]) if single else inside


def _robot_hand_mask(pts: np.ndarray, obs: Observation) -> np.ndarray:
    """Mask out Panda wrist/hand/upper-finger points geometrically in TCP frame (E(3)-equivariant)."""
    tcp = obs.tcp[:3]
    dxy = np.linalg.norm(pts[:, :2] - tcp[:2], axis=1)
    # Wrist/hand body sits strictly above TCP (+0.024m upward from grasp center)
    in_hand = (dxy < 0.075) & (pts[:, 2] > tcp[2] + 0.024) & (pts[:, 2] < tcp[2] + 0.22)
    return in_hand


@dataclass
class BinModel:
    """Measured 3D geometry of the target receptacle (bin)."""

    center_xy: np.ndarray
    rim_z: float
    interior_z: float
    outer_size: np.ndarray
    inner_bounds: np.ndarray
    opening_axes_xy: np.ndarray
    safe_radius: float

    def contains_xy(self, xy: np.ndarray, margin_m: float = 0.012) -> Any:
        return _obb_contains_points(xy, self.center_xy, self.outer_size, self.opening_axes_xy, margin_m)


@dataclass
class ButtonModel:
    """Measured 3D geometry of the stop button."""

    center_xy: np.ndarray
    top_z: float
    base_z: float
    size_xy: np.ndarray
    cap_size_xy: np.ndarray
    axes_xy: np.ndarray

    def contains_xy(self, xy: np.ndarray, margin_m: float = 0.010) -> Any:
        return _obb_contains_points(xy, self.center_xy, self.size_xy, self.axes_xy, margin_m)


@dataclass
class PlatformModel:
    """Measured SO(2)-invariant elevated flat platform (e.g., conveyor belt)."""

    surface_z: float
    center_xy: np.ndarray
    size_xy: np.ndarray
    axes_xy: np.ndarray
    area_m2: float

    def contains_xy(self, xy: np.ndarray, margin_m: float = 0.015) -> Any:
        return _obb_contains_points(xy, self.center_xy, self.size_xy, self.axes_xy, margin_m)

    def corners_xy(self) -> np.ndarray:
        half = self.size_xy * 0.5
        return np.array(
            [
                self.center_xy + sx * half[0] * self.axes_xy[0] + sy * half[1] * self.axes_xy[1]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
            ],
            dtype=float,
        )


@dataclass
class SceneModel:
    """Static scene landmarks grounded in live RGB-D measurements."""

    support_z: float
    bin: BinModel
    button: ButtonModel
    platform: PlatformModel | None
    robot_base_xy: np.ndarray | None
    initial_tcp: np.ndarray
    open_finger_m: float = 0.040
    scene_v_ref: float = 0.7
    wb_gain: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=np.float32))

    def local_support_z(self, xy: np.ndarray) -> float:
        if self.platform is not None and bool(self.platform.contains_xy(xy, margin_m=0.015)):
            return self.platform.surface_z
        return self.support_z

    def refresh_illumination(self, obs: Observation) -> None:
        gain, v_ref = estimate_illumination(obs)
        self.wb_gain = gain
        self.scene_v_ref = v_ref


@dataclass
class CubeObs:
    """Single-frame RGB-D measurement of a cube candidate."""

    xyz: np.ndarray  # [cx, cy, mid_z]
    top_z: float
    bottom_z: float
    size_xy: np.ndarray
    color: str
    rgb_median: np.ndarray
    yaw_rad: float
    points: int
    views: list[str] = field(default_factory=list)
    on_platform: bool = False
    edge_clipped: bool = False

    @property
    def height_m(self) -> float:
        return max(0.014, float(self.top_z - self.bottom_z))


def _extract_components(
    obs: Observation,
    support_z: float,
    *,
    max_height_m: float = 0.35,
    min_height_m: float = 0.008,
    views: tuple[str, ...] = ("front", "wrist"),
) -> list[dict[str, Any]]:
    """Segment elevated depth-connected components with robust quantiles and SO(2)-invariant OBBs."""
    raw: list[dict[str, Any]] = []
    for cname in views:
        if cname not in obs.cameras:
            continue
        cam = obs.cameras[cname]
        valid = np.isfinite(cam.depth_m) & (cam.depth_m > 0.05) & (cam.depth_m < 2.2)
        pts, uv = backproject(cam, mask=valid)
        if len(pts) == 0:
            continue
        above = np.zeros(cam.depth_m.shape, bool)
        keep = (pts[:, 2] > support_z + min_height_m) & (pts[:, 2] < support_z + max_height_m)
        keep &= ~_robot_hand_mask(pts, obs)
        if not keep.any():
            continue
        above[uv[keep, 1], uv[keep, 0]] = True
        for comp_mask in depth_components(cam, above, jump_m=0.015):
            n_px = int(comp_mask.sum())
            if n_px < 20:
                continue
            cp, _ = backproject(cam, mask=comp_mask)
            cc = cam.rgb[comp_mask]
            center_xy, obb_size, obb_axes = _fit_obb_xy(cp[:, :2])
            # Robust quantiles immune to single flying depth pixels!
            z_lo = float(np.quantile(cp[:, 2], 0.02))
            z_hi = float(np.quantile(cp[:, 2], 0.98))
            ys_px, xs_px = np.nonzero(comp_mask)
            h_img, w_img = cam.depth_m.shape
            clipped = bool(
                xs_px.min() <= 2 or ys_px.min() <= 2 or xs_px.max() >= w_img - 3 or ys_px.max() >= h_img - 3
            )
            raw.append(
                {
                    "view": cname,
                    "points": cp,
                    "rgb": cc,
                    "center_xy": center_xy,
                    "obb_size": obb_size,
                    "obb_axes": obb_axes,
                    "z_lo": z_lo,
                    "z_hi": z_hi,
                    "span_z": z_hi - z_lo,
                    "med": np.median(cp, axis=0),
                    "pixels": n_px,
                    "clipped": clipped,
                }
            )
    return raw


def _merge_components(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group cross-view depth components belonging to the same physical 3D object (SO(2)-invariant)."""
    groups: list[dict[str, Any]] = []
    for item in sorted(raw, key=lambda r: -r["pixels"]):
        placed = False
        item_max = float(item["obb_size"].max())
        for g in groups:
            if any(m["view"] == item["view"] for m in g["members"]):
                continue
            g_max = float(g["obb_size"].max())
            if max(item_max, g_max) / max(min(item_max, g_max), 1e-4) > 2.2:
                continue
            dist = float(np.linalg.norm(item["center_xy"] - g["center_xy"]))
            in_g = bool(_obb_contains_points(item["center_xy"], g["center_xy"], g["obb_size"], g["obb_axes"], 0.02))
            in_i = bool(_obb_contains_points(g["center_xy"], item["center_xy"], item["obb_size"], item["obb_axes"], 0.02))
            if (in_g or in_i) and dist < max(0.055, 0.55 * max(item_max, g_max)):
                g["members"].append(item)
                g["points"] = np.vstack([g["points"], item["points"]])
                g["rgb"] = np.vstack([g["rgb"], item["rgb"]])
                g["z_lo"] = float(np.quantile(g["points"][:, 2], 0.02))
                g["z_hi"] = float(np.quantile(g["points"][:, 2], 0.98))
                g["span_z"] = g["z_hi"] - g["z_lo"]
                c_xy, sz, ax = _fit_obb_xy(g["points"][:, :2])
                g["center_xy"] = c_xy
                g["obb_size"] = sz
                g["obb_axes"] = ax
                g["med"] = np.median(g["points"], axis=0)
                g["pixels"] += item["pixels"]
                placed = True
                break
        if not placed:
            groups.append(
                {
                    "members": [item],
                    "points": item["points"],
                    "rgb": item["rgb"],
                    "center_xy": item["center_xy"].copy(),
                    "obb_size": item["obb_size"].copy(),
                    "obb_axes": item["obb_axes"].copy(),
                    "z_lo": item["z_lo"],
                    "z_hi": item["z_hi"],
                    "span_z": item["span_z"],
                    "med": item["med"].copy(),
                    "pixels": item["pixels"],
                }
            )
    return groups


def _try_fit_platform(group: dict[str, Any], support_z: float) -> PlatformModel | None:
    """Detect an elevated flat platform via dominant planar Z-mode (robust to noise, thickness & cubes)."""
    if float(group["obb_size"].max()) < 0.22 or group["pixels"] < 800:
        return None
    pts = group["points"]
    zs = pts[:, 2]
    # Find dominant horizontal height mode via 4mm histogram bins
    lo_z = float(np.quantile(zs, 0.02))
    hi_z = float(np.quantile(zs, 0.98))
    if hi_z - support_z > 0.16 or lo_z < support_z + 0.004:
        return None
    n_bins = max(3, int(np.ceil((hi_z - lo_z + 0.01) / 0.004)))
    hist, edges = np.histogram(zs, bins=n_bins, range=(lo_z - 0.002, hi_z + 0.002))
    peak_i = int(np.argmax(hist))
    z_mode = 0.5 * float(edges[peak_i] + edges[peak_i + 1])
    inliers = np.abs(zs - z_mode) <= 0.009
    # Require a substantial horizontal planar slab (allows touching cubes to occupy up to 40% of pixels!)
    if float(inliers.mean()) < 0.55 or int(inliers.sum()) < 600:
        return None
    plat_z = float(np.median(zs[inliers]))
    if not (0.006 <= plat_z - support_z <= 0.12):
        return None
    c_xy, sz_xy, ax_xy = _fit_obb_xy(pts[inliers, :2])
    area = float(sz_xy[0] * sz_xy[1])
    if float(sz_xy.max()) < 0.22 or area < 0.04:
        return None
    return PlatformModel(
        surface_z=plat_z,
        center_xy=c_xy,
        size_xy=sz_xy,
        axes_xy=ax_xy,
        area_m2=area,
    )


def _try_fit_bin(group: dict[str, Any]) -> BinModel | None:
    """Attempt to fit a rectangular open receptacle rim to a component group."""
    obb = group["obb_size"]
    if min(obb) < 0.055 or max(obb) > 0.35 or group["span_z"] > 0.18:
        return None

    candidates: list[tuple[int, np.ndarray]] = []
    for m in group["members"]:
        if not m["clipped"]:
            prio = 2 if m["view"] == "front" else 1
            candidates.append((prio, m["points"]))
    candidates.append((3, group["points"]))
    all_unclipped = all(not m["clipped"] for m in group["members"])
    order = sorted(
        candidates,
        key=lambda x: (1 if (all_unclipped and x[0] == 3) else 0, x[0]),
        reverse=True,
    )

    for _, cloud in order:
        try:
            rg = rim_geometry(cloud)
        except NeedObservation:
            continue
        outer = np.asarray(rg["outer_size_m"], float)
        if max(outer) / max(min(outer), 1e-4) > 2.3:
            continue
        return BinModel(
            center_xy=np.asarray(rg["center_xy_m"], float),
            rim_z=float(rg["rim_z_m"]),
            interior_z=float(rg["interior_z_m"]),
            outer_size=outer,
            inner_bounds=np.asarray(rg["inner_bounds_m"], float),
            opening_axes_xy=np.asarray(rg["opening_axes_xy"], float).reshape(2, 2),
            safe_radius=float(rg["safe_radius_m"]),
        )
    return None


def _fallback_fit_bin(obs: Observation, support_z: float) -> BinModel | None:
    """Color-agnostic fallback bin finder using geometric rim depression (any interior color/depth)."""
    clouds = []
    for cname in ("front", "wrist"):
        if cname not in obs.cameras:
            continue
        cam = obs.cameras[cname]
        valid = np.isfinite(cam.depth_m) & (cam.depth_m > 0.05) & (cam.depth_m < 2.2)
        pts, _ = backproject(cam, mask=valid)
        if len(pts) == 0:
            continue
        keep = (pts[:, 2] > support_z + 0.003) & (pts[:, 2] < support_z + 0.20) & (~_robot_hand_mask(pts, obs))
        if keep.any():
            clouds.append(pts[keep])
    if not clouds:
        return None
    w_cloud = np.vstack(clouds)
    if len(w_cloud) < 80:
        return None

    # Rasterize top height map on a 1cm XY grid and look for local elevated rings surrounding depressed centers
    lo = w_cloud[:, :2].min(axis=0)
    hi = w_cloud[:, :2].max(axis=0)
    cell = 0.010
    nx = int(np.ceil((hi[0] - lo[0]) / cell)) + 3
    ny = int(np.ceil((hi[1] - lo[1]) / cell)) + 3
    if nx * ny > 100_000:
        return None
    z_grid = np.full((nx, ny), support_z, dtype=float)
    gx = np.clip(np.floor((w_cloud[:, 0] - lo[0]) / cell).astype(int) + 1, 0, nx - 1)
    gy = np.clip(np.floor((w_cloud[:, 1] - lo[1]) / cell).astype(int) + 1, 0, ny - 1)
    np.maximum.at(z_grid, (gx, gy), w_cloud[:, 2])

    # A hollow bin has a 4-sided raised neighborhood around a depressed interior pixel
    max_ring = ndimage.maximum_filter(z_grid, size=9)
    dep = (max_ring - z_grid > 0.014) & (max_ring > support_z + 0.025)
    lab, n_lab = ndimage.label(dep)
    seeds: list[tuple[int, np.ndarray]] = []
    for i in range(1, n_lab + 1):
        rc = np.argwhere(lab == i)
        if len(rc) < 6:
            continue
        med_rc = np.median(rc, axis=0)
        seeds.append((len(rc), np.array([(med_rc[0] - 0.5) * cell + lo[0], (med_rc[1] - 0.5) * cell + lo[1]])))

    for _, center_est in sorted(seeds, key=lambda x: -x[0])[:6]:
        for radius in (0.09, 0.13, 0.17):
            local = w_cloud[np.linalg.norm(w_cloud[:, :2] - center_est, axis=1) < radius]
            if len(local) < 50:
                continue
            try:
                rg = rim_geometry(local)
            except NeedObservation:
                continue
            outer = np.asarray(rg["outer_size_m"], float)
            if max(outer) / max(min(outer), 1e-4) > 2.3:
                continue
            return BinModel(
                center_xy=np.asarray(rg["center_xy_m"], float),
                rim_z=float(rg["rim_z_m"]),
                interior_z=float(rg["interior_z_m"]),
                outer_size=outer,
                inner_bounds=np.asarray(rg["inner_bounds_m"], float),
                opening_axes_xy=np.asarray(rg["opening_axes_xy"], float).reshape(2, 2),
                safe_radius=float(rg["safe_radius_m"]),
            )
    return None


def _extract_button_from_cloud(pts: np.ndarray, support_z: float) -> ButtonModel:
    """Measure SO(2)-invariant button cap center and vertical profile from its 3D point cloud."""
    zmax = float(np.quantile(pts[:, 2], 0.98))
    zmin = float(max(support_z, np.quantile(pts[:, 2], 0.04)))
    h = max(0.010, zmax - zmin)
    cap_band = max(0.005, min(0.012, 0.22 * h))
    cap = pts[pts[:, 2] >= zmax - cap_band]
    if len(cap) < 12:
        cap = pts[pts[:, 2] >= zmax - 2.0 * cap_band]
    all_center, all_size, all_axes = _fit_obb_xy(pts[:, :2])
    if len(cap) >= 8:
        cap_center, cap_size, _ = _fit_obb_xy(cap[:, :2])
    else:
        cap_center = all_center
        cap_size = all_size * 0.6
    return ButtonModel(
        center_xy=cap_center,
        top_z=zmax,
        base_z=zmin,
        size_xy=all_size,
        cap_size_xy=cap_size,
        axes_xy=all_axes,
    )


def discover_scene(
    obs: Observation,
    perception: Perception,
    *,
    target_colors: set[str] | None = None,
) -> SceneModel:
    """Discover tabletop support, optional elevated conveyor platform, bin, and button from RGB-D."""
    sup = perception.estimate_support(obs)
    support_z = float(sup["center"][2])
    wb_gain, scene_v_ref = estimate_illumination(obs)
    open_finger_m = float(np.mean(obs.fingers_m)) if len(obs.fingers_m) else 0.040
    if open_finger_m < 0.025:
        open_finger_m = 0.040

    raw = _extract_components(obs, support_z, max_height_m=0.38, min_height_m=0.008)
    groups = _merge_components(raw)

    platform: PlatformModel | None = None
    bin_model: BinModel | None = None
    robot_base_xy: np.ndarray | None = None
    robot_base_px: int = -1
    remaining_groups: list[dict[str, Any]] = []

    # Pass 1: Detect elevated flat platform (dominant planar mode, robust to cubes/noise/thickness)
    # and try hollow-rim bin fitting BEFORE classifying tall objects as robot pedestal!
    for g in groups:
        plat = _try_fit_platform(g, support_z)
        if plat is not None:
            if platform is None or plat.area_m2 > platform.area_m2:
                platform = plat
            continue
        if bin_model is None:
            bm = _try_fit_bin(g)
            if bm is not None:
                bin_model = bm
                continue
        # Grounded robot pedestal: extends high above workspace AND reaches near the tabletop;
        # keep strictly the single largest pedestal (never overwritten by smaller detached links!).
        height = float(g["z_hi"] - support_z)
        grounded = float(g["z_lo"] - support_z) < 0.045
        if height > 0.095 and grounded:
            if g["pixels"] > robot_base_px:
                robot_base_px = g["pixels"]
                robot_base_xy = g["med"][:2].copy()
            continue
        if height > 0.14:
            # Floating upper arm segment — skip without touching robot_base_xy
            continue
        remaining_groups.append(g)

    if bin_model is None:
        bin_model = _fallback_fit_bin(obs, support_z)
    if bin_model is None:
        raise NeedObservation("Unable to locate open receptacle rim in RGB-D observations")

    # Pass 2: Stop button via scale-invariant stepped-profile & fixture scoring (no sample-tuned width!)
    requested = target_colors or set()
    btn_candidates: list[tuple[float, dict[str, Any]]] = []
    for g in remaining_groups:
        if bool(bin_model.contains_xy(g["center_xy"], margin_m=0.018)):
            continue
        obb = g["obb_size"]
        min_xy = float(min(obb))
        max_xy = float(max(obb))
        height = float(g["z_hi"] - support_z)
        if not (0.025 <= min_xy <= 0.20 and max_xy <= 0.22 and 0.008 <= height <= 0.095):
            continue
        aspect = max_xy / max(min_xy, 1e-4)
        if aspect > 1.9:
            continue

        pts = g["points"]
        zmax = float(np.quantile(pts[:, 2], 0.98))
        cap_band = max(0.005, min(0.012, 0.24 * height))
        cap = pts[pts[:, 2] >= zmax - cap_band]
        if len(cap) >= 8:
            cap_c, cap_sz, _ = _fit_obb_xy(cap[:, :2])
            cap_ratio = float(max(cap_sz)) / max(max_xy, 1e-4)
            concentric = float(np.linalg.norm(cap_c - g["center_xy"])) <= 0.25 * max_xy
        else:
            cap_ratio = 1.0
            concentric = False

        # Stepped 2-tier concentric profile strongly separates buttons from flat cubes / cube clusters!
        stepped_score = 4.0 if (0.28 <= cap_ratio <= 0.84 and concentric) else -1.0

        # Base chromaticity: buttons typically have an achromatic base, whereas target cubes are saturated
        base_m = pts[:, 2] < zmax - cap_band
        base_rgb = g["rgb"][base_m] if int(base_m.sum()) >= 10 else g["rgb"]
        _, s_base, _ = linear_hsv(base_rgb, wb_gain=wb_gain)
        achrom_score = 2.2 * float(1.0 - np.clip(np.median(s_base), 0.0, 1.0))

        # Penalize objects whose dominant color matches a requested target cube color when unstepped
        obj_col = classify_rgb(np.median(g["rgb"], axis=0), scene_v_ref=scene_v_ref, wb_gain=wb_gain)
        target_pen = -2.5 if (obj_col in requested and stepped_score < 0.0) else 0.0

        # Low-profile ratio (buttons are typically wider than tall: height < 0.65 * max_xy, vs cubes ~1.0)
        flat_bonus = 1.5 if height < 0.65 * max_xy else -0.5

        # Penalize objects resting on the elevated moving platform
        on_plat_pen = (
            -3.5
            if (platform is not None and bool(platform.contains_xy(g["center_xy"], margin_m=-0.01)))
            else 0.0
        )
        # Prefer compact square-ish aspect ratio over elongated clusters (e.g., 2 touching cubes have aspect ~2)
        aspect_pen = -2.0 * max(0.0, aspect - 1.25)

        score = stepped_score + achrom_score + target_pen + flat_bonus + on_plat_pen + aspect_pen
        btn_candidates.append((score, g))

    if not btn_candidates:
        raise NeedObservation("Unable to locate stop button in RGB-D observations")

    btn_candidates.sort(key=lambda x: -x[0])
    best_btn_group = btn_candidates[0][1]
    unclipped = [m["points"] for m in best_btn_group["members"] if not m["clipped"]]
    btn_cloud = np.vstack(unclipped) if unclipped else best_btn_group["points"]
    button_model = _extract_button_from_cloud(btn_cloud, support_z)

    return SceneModel(
        support_z=support_z,
        bin=bin_model,
        button=button_model,
        platform=platform,
        robot_base_xy=robot_base_xy,
        initial_tcp=obs.tcp.copy(),
        open_finger_m=open_finger_m,
        scene_v_ref=scene_v_ref,
        wb_gain=wb_gain,
    )


def refine_bin_overhead(obs: Observation, scene: SceneModel) -> BinModel:
    """Re-measure bin rim center from overhead wrist camera (excludes held cube above rim)."""
    cam = obs.cameras.get("wrist")
    if cam is None:
        return scene.bin
    valid = np.isfinite(cam.depth_m) & (cam.depth_m > 0.04) & (cam.depth_m < 1.0)
    pts, _ = backproject(cam, mask=valid)
    if len(pts) < 40:
        return scene.bin
    bm = scene.bin
    search_r = max(float(bm.outer_size.max()), 0.10) * 1.25
    local = pts[
        (np.linalg.norm(pts[:, :2] - bm.center_xy, axis=1) < search_r)
        & (pts[:, 2] > scene.support_z + 0.004)
        & (pts[:, 2] < bm.rim_z + 0.018)
    ]
    if len(local) < 60:
        return scene.bin
    try:
        rg = rim_geometry(local)
    except NeedObservation:
        return scene.bin
    new_center = np.asarray(rg["center_xy_m"], float)
    if float(np.linalg.norm(new_center - bm.center_xy)) > 0.06:
        return scene.bin
    return BinModel(
        center_xy=new_center,
        rim_z=float(rg["rim_z_m"]),
        interior_z=float(rg["interior_z_m"]),
        outer_size=np.asarray(rg["outer_size_m"], float),
        inner_bounds=np.asarray(rg["inner_bounds_m"], float),
        opening_axes_xy=np.asarray(rg["opening_axes_xy"], float).reshape(2, 2),
        safe_radius=float(rg["safe_radius_m"]),
    )


def refine_button_overhead(obs: Observation, scene: SceneModel) -> ButtonModel:
    """Re-measure button cap center directly beneath the overhead wrist camera."""
    cam = obs.cameras.get("wrist")
    if cam is None:
        return scene.button
    valid = np.isfinite(cam.depth_m) & (cam.depth_m > 0.04) & (cam.depth_m < 0.9)
    pts, _ = backproject(cam, mask=valid)
    if len(pts) < 20:
        return scene.button
    approx = scene.button.center_xy
    search_r = max(float(scene.button.size_xy.max()) * 1.15, 0.075)
    local = pts[
        (np.linalg.norm(pts[:, :2] - approx, axis=1) < search_r)
        & (pts[:, 2] > scene.support_z + 0.006)
        & (pts[:, 2] < scene.support_z + 0.11)
        & (~_robot_hand_mask(pts, obs))
    ]
    if len(local) < 25:
        return scene.button
    refined = _extract_button_from_cloud(local, scene.support_z)
    if float(np.linalg.norm(refined.center_xy - approx)) > 0.06:
        return scene.button
    return refined


def _fit_cube_top(
    pts: np.ndarray,
    rgb: np.ndarray,
    local_sup_z: float,
    color_name: str,
    view_name: str,
    edge_clipped: bool,
    on_platform: bool,
) -> CubeObs | None:
    """Extract parallax-free top-surface center and square yaw from a single cube cloud."""
    if len(pts) < 12:
        return None
    top_z = float(np.quantile(pts[:, 2], 0.95))
    height = top_z - local_sup_z
    if not (0.014 <= height <= 0.105):
        return None
    top_band = max(0.007, min(0.014, 0.24 * height))
    top_mask = pts[:, 2] >= top_z - top_band
    top_pts = pts[top_mask] if int(top_mask.sum()) >= 8 else pts
    top_rgb = rgb[top_mask] if int(top_mask.sum()) >= 8 else rgb

    xy = top_pts[:, :2].astype(np.float32)
    if len(xy) >= 5:
        rect = cv2.minAreaRect(xy)
        center_xy = np.array(rect[0], dtype=float)
        size_xy = np.array(rect[1], dtype=float)
        angle_rad = float(np.deg2rad(rect[2]))
        if size_xy[0] < size_xy[1]:
            angle_rad += np.pi / 2.0
    else:
        lo = xy.min(axis=0)
        hi = xy.max(axis=0)
        center_xy = 0.5 * (lo + hi).astype(float)
        size_xy = (hi - lo).astype(float)
        angle_rad = 0.0

    # Normalize yaw into [-pi/4, pi/4) using square 4-fold symmetry
    yaw = ((angle_rad + np.pi / 4.0) % (np.pi / 2.0)) - np.pi / 4.0

    # Scale-consistent cube bounds: proportional to measured cube height
    max_sz = float(max(size_xy))
    min_sz = float(min(size_xy))
    if max_sz < max(0.012, 0.35 * height) or max_sz > min(0.115, 2.2 * height + 0.015) or min_sz < 0.008:
        return None

    mid_z = 0.5 * (local_sup_z + top_z)
    rgb_med = np.median(top_rgb, axis=0).astype(float)
    return CubeObs(
        xyz=np.array([center_xy[0], center_xy[1], mid_z], dtype=float),
        top_z=top_z,
        bottom_z=local_sup_z,
        size_xy=np.sort(size_xy)[::-1],
        color=color_name,
        rgb_median=rgb_med,
        yaw_rad=float(yaw),
        points=int(len(pts)),
        views=[view_name],
        on_platform=on_platform,
        edge_clipped=edge_clipped,
    )


def _split_merged_cubes(
    pts: np.ndarray,
    rgb: np.ndarray,
    local_sup_z: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split touching same-color cubes using scale-equivariant height-derived pitch (Sim(3)-invariant)."""
    top_z = float(np.quantile(pts[:, 2], 0.95))
    cube_h = float(np.clip(top_z - local_sup_z, 0.020, 0.095))
    _, obb_sz, _ = _fit_obb_xy(pts[:, :2])
    # Single cube max planar extent is <= ~1.55 * height (even at 45 deg); only split beyond that!
    if float(max(obb_sz)) <= 1.55 * cube_h:
        return [(pts, rgb)]

    lo = pts[:, :2].min(axis=0)
    top_band = max(0.008, 0.25 * cube_h)
    top_m = pts[:, 2] >= top_z - top_band
    tpts = pts[top_m] if int(top_m.sum()) >= 15 else pts

    cell = max(0.003, cube_h / 8.0)
    gx = np.floor((tpts[:, 0] - lo[0]) / cell).astype(int)
    gy = np.floor((tpts[:, 1] - lo[1]) / cell).astype(int)
    nx = int(gx.max()) + 3
    ny = int(gy.max()) + 3
    grid = np.zeros((nx, ny), dtype=np.uint8)
    grid[gx + 1, gy + 1] = 1
    grid = ndimage.binary_closing(grid, iterations=1).astype(np.uint8)
    dist = ndimage.gaussian_filter(ndimage.distance_transform_edt(grid), sigma=1.0)
    max_f = ndimage.maximum_filter(dist, size=5)
    raw_peaks = np.argwhere((dist >= max_f - 1e-6) & (dist >= 1.4))

    min_sep = 0.78 * cube_h
    order = np.argsort([dist[r, c] for r, c in raw_peaks])[::-1]
    kept_centers: list[np.ndarray] = []
    for idx in order:
        r, c = raw_peaks[idx]
        xy_c = np.array([(r - 0.5) * cell + lo[0], (c - 0.5) * cell + lo[1]], dtype=float)
        if all(float(np.linalg.norm(xy_c - prev)) >= min_sep for prev in kept_centers):
            kept_centers.append(xy_c)

    if len(kept_centers) <= 1:
        c_xy, sz_xy, ax_xy = _fit_obb_xy(pts[:, :2])
        axis_idx = int(np.argmax(sz_xy))
        proj = (pts[:, :2] - c_xy) @ ax_xy[axis_idx]
        n_split = max(2, int(np.round(sz_xy[axis_idx] / (1.08 * cube_h))))
        edges = np.linspace(float(proj.min()), float(proj.max()), n_split + 1)
        out = []
        for k in range(n_split):
            m = (proj >= edges[k]) & (proj <= edges[k + 1] + 1e-6)
            if int(m.sum()) >= 12:
                out.append((pts[m], rgb[m]))
        return out or [(pts, rgb)]

    centers = np.asarray(kept_centers, dtype=float)
    d2 = ((pts[:, None, :2] - centers[None, :, :]) ** 2).sum(axis=-1)
    labels = np.argmin(d2, axis=1)
    out = []
    for k in range(len(centers)):
        m = labels == k
        if int(m.sum()) >= 12:
            out.append((pts[m], rgb[m]))
    return out or [(pts, rgb)]


def detect_cubes(
    obs: Observation,
    scene: SceneModel,
    *,
    views: tuple[str, ...] | None = None,
    include_achromatic: set[str] | None = None,
    allow_bin_rim: bool = False,
) -> list[CubeObs]:
    """Detect all live tabletop/conveyor cubes across cameras with WB-adapted color & scale-invariant splitting."""
    scene.refresh_illumination(obs)
    wb_gain = scene.wb_gain
    v_ref = scene.scene_v_ref

    if views is None:
        views = ("front", "wrist") if obs.tcp[2] > scene.support_z + 0.085 else ("front",)

    min_sat_v = max(0.035, min(0.11, 0.14 * v_ref))
    achromatic_targets = include_achromatic or set()
    per_view: list[CubeObs] = []

    for cname in views:
        if cname not in obs.cameras:
            continue
        cam = obs.cameras[cname]
        d_img = cam.depth_m
        h_img, w_img = d_img.shape
        valid = np.isfinite(d_img) & (d_img > 0.035) & (d_img < 2.2)
        pts, uv = backproject(cam, mask=valid)
        if len(pts) == 0:
            continue

        # Vectorized SO(2)-invariant local support height (includes bin rim when recovering bounced cubes!)
        if scene.platform is not None:
            on_plat = scene.platform.contains_xy(pts[:, :2], margin_m=0.015)
            local_z = np.where(on_plat, scene.platform.surface_z, scene.support_z)
        else:
            on_plat = np.zeros(len(pts), dtype=bool)
            local_z = np.full(len(pts), scene.support_z, dtype=float)

        in_bin = scene.bin.contains_xy(pts[:, :2], margin_m=0.012)
        if allow_bin_rim:
            local_z = np.where(in_bin, scene.bin.rim_z, local_z)

        rel_z = pts[:, 2] - local_z
        # Allow cubes up to ~9.5cm tall (covers 0.5x..2.0x cube scale) while excluding upper arm
        keep = (rel_z >= 0.010) & (rel_z <= 0.100) & (~_robot_hand_mask(pts, obs))
        if not keep.any():
            continue

        # Exclude grounded robot base column, stop button OBB, and (normally) bin OBB
        if scene.robot_base_xy is not None:
            keep &= np.linalg.norm(pts[:, :2] - scene.robot_base_xy, axis=1) > 0.14
        if not allow_bin_rim:
            keep &= ~in_bin
        keep &= ~scene.button.contains_xy(pts[:, :2], margin_m=0.008)
        if not keep.any():
            continue

        fg_mask = np.zeros((h_img, w_img), dtype=bool)
        ku = uv[keep, 0]
        kv = uv[keep, 1]
        fg_mask[kv, ku] = True

        pts_grid = np.zeros((h_img, w_img, 3), dtype=np.float32)
        pts_grid[kv, ku] = pts[keep].astype(np.float32)

        h_deg, s_lin, v_srgb = linear_hsv(cam.rgb, wb_gain=wb_gain)
        sat_ok = fg_mask & (s_lin >= 0.32) & (v_srgb >= min_sat_v)
        hue_bins = np.digitize(h_deg, _LINEAR_HUE_EDGES_DEG) % len(CANONICAL_SAT_COLORS)

        color_masks: list[tuple[str, np.ndarray]] = []
        for idx, col in enumerate(CANONICAL_SAT_COLORS):
            cm = sat_ok & (hue_bins == idx)
            if int(cm.sum()) >= 14:
                color_masks.append((col, cm))

        if achromatic_targets:
            achrom = fg_mask & (s_lin < 0.26)
            # Exclude robot gripper fingers near TCP when arm is close to surface
            if obs.tcp[2] < scene.support_z + 0.15:
                near_tcp = np.zeros((h_img, w_img), dtype=bool)
                nt = keep & (np.linalg.norm(pts[:, :2] - obs.tcp[:2], axis=1) < 0.068)
                near_tcp[uv[nt, 1], uv[nt, 0]] = True
                achrom &= ~near_tcp
            white_th = 0.72 * v_ref
            black_th = max(0.05, 0.22 * v_ref)
            if "white" in achromatic_targets:
                wm = achrom & (v_srgb > white_th)
                if int(wm.sum()) >= 14:
                    color_masks.append(("white", wm))
            if "black" in achromatic_targets:
                bm = achrom & (v_srgb < black_th)
                if int(bm.sum()) >= 14:
                    color_masks.append(("black", bm))
            if "gray" in achromatic_targets:
                gm = achrom & (v_srgb >= black_th) & (v_srgb <= white_th)
                if int(gm.sum()) >= 14:
                    color_masks.append(("gray", gm))

        for col, cmask in color_masks:
            lab, n_lab = ndimage.label(cmask)
            if n_lab == 0:
                continue
            slices = ndimage.find_objects(lab)
            for idx_l, sl in enumerate(slices, 1):
                if sl is None:
                    continue
                sub_m = lab[sl] == idx_l
                if int(sub_m.sum()) < 14:
                    continue
                sub_d = d_img[sl][sub_m]
                if float(sub_d.max() - sub_d.min()) > 0.065:
                    full_m = np.zeros((h_img, w_img), dtype=bool)
                    full_m[sl] = sub_m
                    comp_list = [
                        (c_m, pts_grid[c_m].astype(float), cam.rgb[c_m])
                        for c_m in depth_components(cam, full_m, jump_m=0.015)
                        if int(c_m.sum()) >= 14
                    ]
                else:
                    comp_list = [(None, pts_grid[sl][sub_m].astype(float), cam.rgb[sl][sub_m])]

                y0, y1 = sl[0].start, sl[0].stop
                x0, x1 = sl[1].start, sl[1].stop
                sl_clipped = bool(x0 <= 2 or y0 <= 2 or x1 >= w_img - 2 or y1 >= h_img - 2)

                for c_m, cpts, crgb in comp_list:
                    if c_m is not None:
                        ys_p, xs_p = np.nonzero(c_m)
                        clipped = bool(
                            xs_p.min() <= 2
                            or ys_p.min() <= 2
                            or xs_p.max() >= w_img - 3
                            or ys_p.max() >= h_img - 3
                        )
                    else:
                        clipped = sl_clipped
                    xy_m = np.median(cpts[:, :2], axis=0)
                    on_b = allow_bin_rim and bool(scene.bin.contains_xy(xy_m, margin_m=0.012))
                    on_p = (not on_b) and bool(
                        scene.platform is not None and scene.platform.contains_xy(xy_m, margin_m=0.015)
                    )
                    lsz_c = (
                        scene.bin.rim_z
                        if on_b
                        else (scene.platform.surface_z if on_p and scene.platform is not None else scene.support_z)
                    )
                    for sub_pts, sub_rgb in _split_merged_cubes(cpts, crgb, lsz_c):
                        cube = _fit_cube_top(sub_pts, sub_rgb, lsz_c, col, cname, clipped, on_p)
                        if cube is not None:
                            per_view.append(cube)

    # Cross-view fusion ONLY (never merge two distinct split cubes from the SAME camera view!)
    fused: list[CubeObs] = []
    per_view.sort(
        key=lambda c: (
            0 if c.edge_clipped else 1,
            1 if "wrist" in c.views else 0,
            c.points,
        ),
        reverse=True,
    )
    for det in per_view:
        det_view = det.views[0]
        matched = None
        for cur in fused:
            if cur.color != det.color or det_view in cur.views:
                continue
            # Scale-proportional cross-view merge gate
            gate = max(0.018, 0.72 * min(cur.height_m, det.height_m))
            if float(np.linalg.norm(cur.xyz[:2] - det.xyz[:2])) < gate:
                matched = cur
                break
        if matched is None:
            fused.append(det)
        else:
            matched.views.append(det_view)
            matched.points += det.points
            if matched.edge_clipped and not det.edge_clipped:
                matched.xyz = det.xyz.copy()
                matched.top_z = det.top_z
                matched.yaw_rad = det.yaw_rad
                matched.size_xy = det.size_xy.copy()
                matched.edge_clipped = False
            else:
                matched.top_z = 0.7 * matched.top_z + 0.3 * det.top_z
                matched.xyz[2] = 0.5 * (matched.bottom_z + matched.top_z)

    return fused


def inspect_held_cube(
    obs: Observation,
    scene: SceneModel,
) -> tuple[str | None, int]:
    """Visually verify the color (saturated OR achromatic!) of the cube currently clamped between fingers."""
    scene.refresh_illumination(obs)
    wb_gain = scene.wb_gain
    v_ref = scene.scene_v_ref
    tcp = obs.tcp[:3]
    finger_half = float(np.mean(obs.fingers_m)) if len(obs.fingers_m) else 0.020
    box_r = max(0.028, min(0.055, finger_half + 0.022))
    min_sat_v = max(0.035, min(0.10, 0.13 * v_ref))
    best_sat: tuple[int, str] | None = None

    for cname in ("wrist", "front"):
        if cname not in obs.cameras:
            continue
        cam = obs.cameras[cname]
        valid = np.isfinite(cam.depth_m) & (cam.depth_m > 0.025) & (cam.depth_m < 1.6)
        pts, _ = backproject(cam, mask=valid)
        if len(pts) == 0:
            continue
        cols = cam.rgb[valid]
        in_box = (
            (np.linalg.norm(pts[:, :2] - tcp[:2], axis=1) < box_r)
            & (pts[:, 2] > tcp[2] - 0.045)
            & (pts[:, 2] < tcp[2] + 0.038)
            & (pts[:, 2] > scene.local_support_z(tcp[:2]) + 0.025)
        )
        if not in_box.any():
            continue
        c = cols[in_box]
        _, s_lin, v_srgb = linear_hsv(c, wb_gain=wb_gain)
        sat = (s_lin >= 0.32) & (v_srgb >= min_sat_v)
        n_sat = int(sat.sum())
        if n_sat >= 20:
            col_name = classify_rgb(np.median(c[sat], axis=0), scene_v_ref=v_ref, wb_gain=wb_gain)
            score = n_sat * (3 if cname == "wrist" else 1)
            if best_sat is None or score > best_sat[0]:
                best_sat = (score, col_name)

    if best_sat is not None:
        return best_sat[1], best_sat[0]

    # Always check central inter-finger core for achromatic cubes (white/gray/black) too,
    # so accidentally grasping an achromatic distractor is caught even when target is saturated!
    if "wrist" in obs.cameras and finger_half > 0.006:
        cam = obs.cameras["wrist"]
        valid = np.isfinite(cam.depth_m) & (cam.depth_m > 0.025) & (cam.depth_m < 0.5)
        pts, _ = backproject(cam, mask=valid)
        cols = cam.rgb[valid]
        core_r = max(0.008, min(0.022, finger_half - 0.003))
        core = (
            (np.linalg.norm(pts[:, :2] - tcp[:2], axis=1) < core_r)
            & (pts[:, 2] > tcp[2] - 0.030)
            & (pts[:, 2] < tcp[2] + 0.025)
            & (pts[:, 2] > scene.local_support_z(tcp[:2]) + 0.025)
        )
        if int(core.sum()) >= 35:
            col_name = classify_rgb(np.median(cols[core], axis=0), scene_v_ref=v_ref, wb_gain=wb_gain)
            return col_name, int(core.sum())

    return None, 0


def check_drop_bounce(
    obs: Observation,
    scene: SceneModel,
    held_color: str,
) -> CubeObs | None:
    """Check strictly whether a just-released cube perched ON TOP of the bin rim walls.

    Does NOT flag cubes resting or stacked inside the inner bin cavity (works for both vanishing
    and physically persistent/stacked bins) and never flags surrounding tabletop spawns.
    """
    scene.refresh_illumination(obs)
    wb_gain = scene.wb_gain
    v_ref = scene.scene_v_ref
    bm = scene.bin
    min_sat_v = max(0.035, min(0.11, 0.14 * v_ref))
    is_achrom = held_color in ("white", "black", "gray")

    for cname in ("wrist", "front"):
        if cname not in obs.cameras:
            continue
        cam = obs.cameras[cname]
        valid = np.isfinite(cam.depth_m) & (cam.depth_m > 0.04) & (cam.depth_m < 1.8)
        pts, _ = backproject(cam, mask=valid)
        if len(pts) == 0:
            continue
        cols = cam.rgb[valid]

        # Strictly the rim wall band: inside outer bin footprint (+2.2cm), OUTSIDE inner cavity core!
        in_outer = bm.contains_xy(pts[:, :2], margin_m=0.022)
        dist_center = np.linalg.norm(pts[:, :2] - bm.center_xy, axis=1)
        on_rim_wall = (
            in_outer
            & (dist_center >= bm.safe_radius * 0.72)
            & (pts[:, 2] > bm.rim_z + 0.012)
            & (pts[:, 2] < bm.rim_z + 0.095)
            & (~_robot_hand_mask(pts, obs))
        )
        if int(on_rim_wall.sum()) < 25:
            continue

        rpts, rcols = pts[on_rim_wall], cols[on_rim_wall]
        _, s_lin, v_srgb = linear_hsv(rcols, wb_gain=wb_gain)
        keep = (s_lin < 0.26) if is_achrom else ((s_lin >= 0.32) & (v_srgb >= min_sat_v))
        if int(keep.sum()) < 25:
            continue
        col = classify_rgb(np.median(rcols[keep], axis=0), scene_v_ref=v_ref, wb_gain=wb_gain)
        if col == held_color:
            cube = _fit_cube_top(
                rpts[keep],
                rcols[keep],
                bm.rim_z,
                col,
                cname,
                False,
                False,
            )
            if cube is not None and float(np.linalg.norm(cube.xyz[:2] - bm.center_xy)) >= bm.safe_radius * 0.65:
                return cube
    return None
