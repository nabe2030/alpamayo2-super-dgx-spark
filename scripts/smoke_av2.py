"""Run one BF16 forecast on a complete, calibrated AV2 Sensor log.

Example: python smoke_av2.py --model /models/super --log /data/LOG_UUID --timestamp-ns TIME
The timestamp is an absolute AV2 timestamp, with 1.5 s of prior poses and four camera frames per view.
"""

import argparse
import json
from pathlib import Path


def run(model_path, log_path, timestamp_ns, configure_model=None):
    import torch
    import flash_attn_2_cuda
    import av2_inputs as av
    from alpamayo2_super import helper
    from alpamayo2_super.models.alpamayo2_super import Alpamayo2Super

    av.B.FRONT_OFFSETS_US = av.B.OTHER_OFFSETS_US = av.OFFSETS
    log = av.B.AV2Log(log_path)
    model = Alpamayo2Super.from_pretrained(
        str(model_path), dtype=torch.bfloat16, device_map="cuda:0"
    ).eval()
    if configure_model is not None:
        configure_model(model)
    renderer = av.FastRenderer(log)
    try:
        data, _ = av.inputs(log, renderer, timestamp_ns)
        inputs = helper.to_device(
            helper.prepare_model_inputs(data, model.config, model.tokenizer), "cuda"
        )
        torch.cuda.manual_seed_all(42)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            xyz, _, _, extra = model.sample_trajectories_from_data(
                data=inputs,
                top_p=0.98,
                temperature=0.6,
                num_traj_samples=1,
                diffusion_kwargs={"inference_step": 10},
                return_extra=True,
            )
        reason = extra["cot"].item().strip()
        if (
            not reason
            or tuple(xyz.shape[-2:]) != (64, 3)
            or xyz.numel() != 192
            or not torch.isfinite(xyz).all()
        ):
            raise ValueError(
                "Expected nonempty reasoning and one finite 64-point XYZ trajectory"
            )
        return {
            "reason": reason,
            "xyz": xyz.detach().float().cpu().reshape(64, 3).tolist(),
        }
    finally:
        renderer.pool.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, type=Path, help="Local Super checkpoint directory"
    )
    parser.add_argument(
        "--log",
        required=True,
        type=Path,
        help="AV2 log with poses, calibration and all seven ring cameras",
    )
    parser.add_argument("--timestamp-ns", required=True, type=int)
    args = parser.parse_args()
    print(json.dumps(run(args.model, args.log, args.timestamp_ns)))
