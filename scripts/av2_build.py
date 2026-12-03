"""AV2 camera calibration and ego-frame geometry."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

RING = (
    "ring_front_center",
    "ring_front_left",
    "ring_front_right",
    "ring_side_left",
    "ring_side_right",
    "ring_rear_left",
    "ring_rear_right",
)
FRONT_OFFSETS_US = (-2_000_000, -1_000_000, -500_000, -100_000, 0)
OTHER_OFFSETS_US = (-1_000_000, -100_000, 0)
OUT_W, OUT_H = 1920, 1080


CONFIGS = {
    "nat": {
        1: dict(yaw=0, hfov=47, model="pinhole", src=("ring_front_center",)),
        6: dict(yaw=0, hfov=30, model="pinhole", src=("ring_front_center",)),
        0: dict(yaw=45, hfov=62, model="pinhole", src=("ring_front_left",)),
        2: dict(yaw=-45, hfov=62, model="pinhole", src=("ring_front_right",)),
        3: dict(yaw=153, hfov=62, model="pinhole", src=("ring_rear_left",)),
        5: dict(yaw=-153, hfov=62, model="pinhole", src=("ring_rear_right",)),
    },
    "wide_pin": {
        1: dict(yaw=0, hfov=120, model="pinhole"),
        6: dict(yaw=0, hfov=30, model="pinhole", src=("ring_front_center",)),
        0: dict(yaw=90, hfov=120, model="pinhole"),
        2: dict(yaw=-90, hfov=120, model="pinhole"),
        3: dict(yaw=150, hfov=70, model="pinhole"),
        5: dict(yaw=-150, hfov=70, model="pinhole"),
    },
    "wide_ft": {
        1: dict(yaw=0, hfov=120, model="ftheta"),
        6: dict(yaw=0, hfov=30, model="pinhole", src=("ring_front_center",)),
        0: dict(yaw=90, hfov=120, model="ftheta"),
        2: dict(yaw=-90, hfov=120, model="ftheta"),
        3: dict(yaw=150, hfov=70, model="ftheta"),
        5: dict(yaw=-150, hfov=70, model="ftheta"),
    },
}


def derive_config(base: str, **slot_overrides) -> dict:
    """Return a camera configuration with per-slot overrides."""
    cfg = {k: dict(v) for k, v in CONFIGS[base].items()}
    for cam, spec in slot_overrides.items():
        cfg[int(cam.lstrip("c"))] = dict(spec)
    return cfg


CONFIGS["nat_notele"] = derive_config("nat", c6=CONFIGS["nat"][1])
CONFIGS["nat_side"] = derive_config(
    "nat",
    c0=dict(yaw=99, hfov=62, model="pinhole", src=("ring_side_left",)),
    c2=dict(yaw=-99, hfov=62, model="pinhole", src=("ring_side_right",)),
)
CONFIGS["wide_ft_notele"] = derive_config("wide_ft", c6=CONFIGS["wide_ft"][1])

CONFIGS["wide_ft_gray"] = {
    k: dict(v, fill="gray") for k, v in CONFIGS["wide_ft"].items()
}
CONFIGS["wide_ft_edge"] = {
    k: dict(v, fill="edge") for k, v in CONFIGS["wide_ft"].items()
}
CONFIGS["wide_ft_cross60"] = derive_config(
    "wide_ft",
    c0=dict(yaw=60, hfov=120, model="ftheta"),
    c2=dict(yaw=-60, hfov=120, model="ftheta"),
)


class AV2Log:
    """Calibration, camera frames and ego poses from one AV2 Sensor log."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.log_id = self.root.name
        intr = pd.read_feather(self.root / "calibration/intrinsics.feather").set_index(
            "sensor_name"
        )
        ext = pd.read_feather(
            self.root / "calibration/egovehicle_SE3_sensor.feather"
        ).set_index("sensor_name")
        self.cams = {}
        for c in RING:
            i, e = intr.loc[c], ext.loc[c]
            ts = np.array(
                sorted(
                    int(p.stem)
                    for p in (self.root / "sensors/cameras" / c).glob("*.jpg")
                ),
                dtype=np.int64,
            )
            self.cams[c] = dict(
                fx=float(i.fx_px),
                fy=float(i.fy_px),
                cx=float(i.cx_px),
                cy=float(i.cy_px),
                k=(float(i.k1), float(i.k2), float(i.k3)),
                W=int(i.width_px),
                H=int(i.height_px),
                R=R.from_quat([e.qx, e.qy, e.qz, e.qw]).as_matrix(),
                t=np.array([e.tx_m, e.ty_m, e.tz_m]),
                ts=ts,
            )
        p = pd.read_feather(self.root / "city_SE3_egovehicle.feather").sort_values(
            "timestamp_ns"
        )

        keep = np.concatenate([[True], np.diff(p.timestamp_ns.values) >= 1000])
        p = p[keep]
        self.pose_ts = p.timestamp_ns.values.astype(np.int64)
        self._pose_t0 = int(self.pose_ts[0])
        self.pose_xyz = p[["tx_m", "ty_m", "tz_m"]].values.astype(np.float64)
        self.pose_rot = R.from_quat(p[["qx", "qy", "qz", "qw"]].values)
        self._slerp = Slerp(
            (self.pose_ts - self._pose_t0).astype(np.float64), self.pose_rot
        )

        self.t_origin_ns = int(self.pose_ts[0])

        self.t_rel_origin_ns = int(self.cams["ring_front_center"]["ts"][0])

    def t0_from_rel(self, t0_rel_s: float) -> int:
        """Choose a front-center timestamp near the requested offset."""
        ts = self.cams["ring_front_center"]["ts"]
        target = self.t_rel_origin_ns + int(round(t0_rel_s * 1e9))

        lo = max(c["ts"][0] for c in self.cams.values()) + 2_000_000_000
        hi = int(self.pose_ts[-1]) - 6_400_000_000
        ok = ts[(ts >= lo) & (ts <= hi)]
        return int(ok[np.argmin(np.abs(ok - target))])

    def frame_at_or_before(self, cam: str, t_ns: int, tol_ns: int = 1_000_000) -> int:
        """Return the last frame at or before the requested time, allowing 1 ms of jitter."""

        ts = self.cams[cam]["ts"]
        i = np.searchsorted(ts, t_ns + tol_ns, side="right") - 1
        if i < 0:
            raise ValueError(
                f"{cam}: {t_ns} has no frame at or before the requested time"
            )
        return int(ts[i])

    def poses(self, t_ns: np.ndarray):
        t_ns = np.asarray(t_ns, dtype=np.int64)
        if t_ns.min() < self.pose_ts[0] or t_ns.max() > self.pose_ts[-1]:
            raise ValueError("Requested time is outside the available ego poses")
        rel = (t_ns - self._pose_t0).astype(np.float64)
        prel = (self.pose_ts - self._pose_t0).astype(np.float64)
        xyz = np.stack(
            [np.interp(rel, prel, self.pose_xyz[:, j]) for j in range(3)], -1
        )
        return xyz, self._slerp(rel)

    def local_traj(self, t0_ns: int, offsets_us: np.ndarray):
        """Interpolate positions and rotations in the ego frame at the forecast origin."""
        xyz, rot = self.poses(t0_ns + np.asarray(offsets_us, dtype=np.int64) * 1000)
        xyz0, rot0 = self.poses(np.array([t0_ns]))
        inv = rot0[0].inv()
        return inv.apply(xyz - xyz0[0]), (inv * rot).as_matrix()

    def image(self, cam: str, t_ns: int) -> np.ndarray:
        return np.asarray(
            Image.open(self.root / "sensors/cameras" / cam / f"{t_ns}.jpg").convert(
                "RGB"
            )
        )


def _undistorted_rmax(k, rd_max):
    """Bound the undistorted radius within the monotonic distortion interval."""
    r = np.linspace(0, 3, 30001)
    rd = r * (1 + k[0] * r**2 + k[1] * r**4 + k[2] * r**6)
    mono = np.argmax(np.diff(rd) <= 0) if np.any(np.diff(rd) <= 0) else len(r) - 1
    r, rd = r[: mono + 1], rd[: mono + 1]
    hit = np.nonzero(rd >= rd_max)[0]
    return float(r[hit[0]] if len(hit) else r[-1])


def ray_dirs(spec: dict, W: int = OUT_W, H: int = OUT_H) -> np.ndarray:
    """Compute one direction per output pixel."""
    hf = math.radians(spec["hfov"])
    u = np.arange(W) + 0.5 - W / 2
    v = np.arange(H) + 0.5 - H / 2
    uu, vv = np.meshgrid(u, v)
    if spec["model"] == "pinhole":
        f = (W / 2) / math.tan(hf / 2)
        d = np.stack([uu / f, vv / f, np.ones_like(uu)], -1)
    elif spec["model"] == "ftheta":
        f = (W / 2) / (hf / 2)
        th = np.hypot(uu, vv) / f
        ph = np.arctan2(vv, uu)
        d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
    else:
        raise ValueError(spec["model"])
    yaw, pitch = math.radians(spec["yaw"]), math.radians(spec.get("pitch", 0.0))
    fwd = np.array(
        [
            math.cos(pitch) * math.cos(yaw),
            math.cos(pitch) * math.sin(yaw),
            -math.sin(pitch),
        ]
    )
    right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    down = np.cross(fwd, right)
    return d[..., :1] * right + d[..., 1:2] * down + d[..., 2:3] * fwd


def build_maps(log: AV2Log, spec: dict):
    """Project virtual camera rays into the calibrated ring cameras."""
    d = ray_dirs(spec)
    best = np.full(d.shape[:2], np.inf)
    owner = np.full(d.shape[:2], -1)
    uvs = []
    srcs = spec.get("src", RING)
    for j, c in enumerate(srcs):
        cm = log.cams[c]
        dc = d @ cm["R"]
        z = dc[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            xn, yn = dc[..., 0] / z, dc[..., 1] / z
        r2 = xn**2 + yn**2
        rd_corner = math.hypot(
            max(cm["cx"], cm["W"] - cm["cx"]) / cm["fx"],
            max(cm["cy"], cm["H"] - cm["cy"]) / cm["fy"],
        )
        rmax = _undistorted_rmax(cm["k"], rd_corner)
        k1, k2, k3 = cm["k"]
        fac = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        uu = cm["fx"] * xn * fac + cm["cx"]
        vv = cm["fy"] * yn * fac + cm["cy"]
        ok = (
            (z > 1e-3)
            & (r2 < rmax**2)
            & (uu >= 0)
            & (uu <= cm["W"] - 1)
            & (vv >= 0)
            & (vv <= cm["H"] - 1)
        )
        better = ok & (r2 < best)
        best[better] = r2[better]
        owner[better] = j
        uvs.append((uu, vv))
    out = []
    for j, c in enumerate(srcs):
        m = owner == j
        if not m.any():
            continue
        cm = log.cams[c]
        uu, vv = uvs[j]
        grid = np.stack([uu / (cm["W"] - 1) * 2 - 1, vv / (cm["H"] - 1) * 2 - 1], -1)
        grid[~m] = -2
        out.append((c, torch.from_numpy(grid).float(), torch.from_numpy(m)))
    return out


_MAP_CACHE: dict = {}


def maps_for(log: AV2Log, spec: dict):
    geo = {k: v for k, v in spec.items() if k != "fill"}
    key = (log.log_id, json.dumps(geo, sort_keys=True))
    if key not in _MAP_CACHE:
        _MAP_CACHE[key] = build_maps(log, geo)
    return _MAP_CACHE[key]
