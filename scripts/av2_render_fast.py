"""Render the six virtual views from AV2 ring cameras."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import av2_build as B


class FastRenderer:
    def __init__(
        self,
        log: B.AV2Log,
        config: str | dict = "wide_ft",
        device: str = "cuda",
        decode: str = "pil_threads",
        threads: int = 8,
        keep_s: float = 2.2,
        out_mode: str = "pinned",
    ):
        self.log, self.device, self.decode = log, device, decode

        self.out_mode = out_mode
        self._buf = None
        self.cfg = B.CONFIGS[config] if isinstance(config, str) else config
        self.keep_ns = int(keep_s * 1e9)
        self.pool = (
            ThreadPoolExecutor(threads)
            if decode in ("pil_threads", "pil_draft")
            else None
        )
        self.maps = {}
        for cid, spec in self.cfg.items():
            ms = B.maps_for(log, spec)
            self.maps[cid] = [
                (
                    c,
                    g[None].to(device),
                    m.to(device)[None],
                    bool(m[B.OUT_H // 2, B.OUT_W // 2]),
                )
                for c, g, m in ms
            ]
            if spec.get("fill", "black") != "black":
                raise ValueError("FastRenderer requires black padding")
        self.frames: dict = {}
        self.out: dict = {}
        self.stats = {"decoded": 0, "rendered": 0, "decode_ms": 0.0, "warp_ms": 0.0}

    def _path(self, cam, t):
        return self.log.root / "sensors/cameras" / cam / f"{t}.jpg"

    def _read(self, key):
        cam, t = key
        if self.decode == "nvjpeg":
            from torchvision.io import read_file

            return key, read_file(str(self._path(cam, t)))
        im = Image.open(self._path(cam, t))
        if self.decode == "pil_draft":
            im.draft("RGB", (im.width // 2, im.height // 2))
        return key, np.asarray(im.convert("RGB"))

    def _load(self, keys):
        keys = [k for k in dict.fromkeys(keys) if k not in self.frames]
        if not keys:
            return
        t = time.perf_counter()
        if self.decode == "nvjpeg":
            from torchvision.io import decode_jpeg

            raw = [self._read(k) for k in keys]
            imgs = decode_jpeg([r for _, r in raw], device=self.device)
            for (k, _), im in zip(raw, imgs):
                self.frames[k] = im[None]
        else:
            it = self.pool.map(self._read, keys) if self.pool else map(self._read, keys)
            for k, a in it:
                self.frames[k] = (
                    torch.from_numpy(a).to(self.device).permute(2, 0, 1)[None]
                )
        self.stats["decoded"] += len(keys)
        self.stats["decode_ms"] += (time.perf_counter() - t) * 1000

    def _evict(self, t_now):
        for k in [k for k in self.frames if k[1] < t_now - self.keep_ns]:
            del self.frames[k]
        for k in [k for k, v in self.out.items() if max(k[1]) < t_now - self.keep_ns]:
            del self.out[k]

    def _warp(self, cid, stamps):
        out = torch.zeros(3, B.OUT_H, B.OUT_W, device=self.device)
        center = None
        for (c, grid, m, is_c), t in zip(self.maps[cid], stamps):
            s = F.grid_sample(
                self.frames[(c, t)].float(),
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )[0]
            out = torch.where(m, s, out)
            if is_c:
                center = t
        center = center if center is not None else stamps[0]
        u8 = out.round().clamp(0, 255).to(torch.uint8)
        return (u8.cpu() if self.out_mode == "cpu" else u8), center

    def frames_for(self, t0_ns):
        """Render four timestamps per virtual camera and return frames, camera IDs and timestamps."""
        reqs = []
        for cid in (0, 1, 2, 3, 5, 6):
            offs = B.FRONT_OFFSETS_US if cid in (1, 6) else B.OTHER_OFFSETS_US
            for off in offs:
                t_req = t0_ns + off * 1000
                stamps = tuple(
                    self.log.frame_at_or_before(c, t_req)
                    for c, _, _, _ in self.maps[cid]
                )
                reqs.append((cid, stamps))
        todo = [r for r in dict.fromkeys(reqs) if r not in self.out]
        self._load(
            [(c, t) for cid, st in todo for (c, _, _, _), t in zip(self.maps[cid], st)]
        )
        t = time.perf_counter()
        for r in todo:
            self.out[r] = self._warp(*r)
        self.stats["rendered"] += len(todo)
        self.stats["warp_ms"] += (time.perf_counter() - t) * 1000
        self._evict(t0_ns - 2_000_000_000)
        if self.out_mode == "cpu":
            imgs = torch.stack([self.out[r][0] for r in reqs])[:, None].contiguous()
        else:
            if self._buf is None:
                self._buf = torch.empty(
                    (len(reqs), 1, 3, B.OUT_H, B.OUT_W),
                    dtype=torch.uint8,
                    pin_memory=True,
                )
            for i, r in enumerate(reqs):
                self._buf[i, 0].copy_(self.out[r][0], non_blocking=True)
            torch.cuda.synchronize()
            imgs = self._buf
        stamps_us = [(self.out[r][1] - self.log.t_origin_ns) // 1000 for r in reqs]
        return imgs, [r[0] for r in reqs], stamps_us
