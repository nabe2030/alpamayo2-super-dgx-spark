import torch
import numpy as np
import av2_build as B
from av2_render_fast import FastRenderer

IDS = (0, 1, 2, 3, 5, 6)
OFFSETS = (-300000, -200000, -100000, 0)


def inputs(log, renderer, t0):
    frames, ids, stamps = renderer.frames_for(t0)
    assert ids == [cid for cid in IDS for _ in OFFSETS]
    expected = t0 + np.array(OFFSETS) * 1000
    timestamps = np.array(stamps).reshape(6, 4) * 1000 + log.t_origin_ns
    for maps in renderer.maps.values():
        for cam, *_ in maps:
            actual = np.array([log.frame_at_or_before(cam, t) for t in expected])
            assert np.all(np.diff(actual) > 0) and np.all(
                abs(actual - expected) < 55_000_000
            )
    xyz, rot = log.local_traj(t0, np.arange(-15, 1) * 100_000)
    assert np.allclose(xyz[-1], 0) and np.allclose(rot[-1], np.eye(3))
    return dict(
        image_frames=frames.reshape(6, 4, 3, B.OUT_H, B.OUT_W),
        camera_indices=torch.tensor(IDS),
        ego_history_xyz=torch.tensor(xyz).float()[None, None],
        ego_history_rot=torch.tensor(rot).float()[None, None],
    ), timestamps
