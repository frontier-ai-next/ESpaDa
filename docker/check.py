"""Run native operations in the interpreter used for each container workload."""

import sys


def check_cuda(role):
    import torch

    version, cuda = {"annotation": ("2.6.0", "12.4"), "transfer": ("2.9.1", "12.8")}[role]
    python = (3, 10) if role == "annotation" else (3, 12)
    if sys.version_info[:2] != python or torch.__version__.split("+")[0] != version or torch.version.cuda != cuda:
        raise RuntimeError(f"Unexpected {role} stack: {sys.version}, torch={torch.__version__}, CUDA={torch.version.cuda}")
    if not torch.cuda.is_available():
        raise RuntimeError(f"{role}: CUDA is unavailable in this container")
    device = "cuda:0"
    if role == "annotation":
        from mmcv.ops import nms
        boxes = torch.tensor([[0, 0, 4, 4], [0, 0, 4, 4]], device=device, dtype=torch.float32)
        _, keep = nms(boxes, torch.tensor([1.0, 0.5], device=device), 0.5)
        if keep.tolist() != [0]:
            raise RuntimeError("Unexpected result from MMCV GPU NMS")
    else:
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("The transfer demo needs GPU bfloat16 support")
        values = torch.ones((16, 16), device=device, dtype=torch.bfloat16)
        if (values @ values)[0, 0].item() != 16:
            raise RuntimeError("bfloat16 matrix multiplication failed")
    print(f"{role}: Python {sys.version.split()[0]}, torch {torch.__version__}, CUDA {cuda}, {torch.cuda.get_device_name(0)}")


def check_renderer(role):
    import mujoco
    import numpy as np
    from OpenGL import GL

    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><light pos="0 -2 2"/>'
        '<camera name="view" pos="0 -2 0" xyaxes="1 0 0 0 0 1"/>'
        '<geom type="sphere" size="0.35" rgba="1 0.2 0.2 1"/>'
        '</worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=64, width=64) as renderer:
        renderer.update_scene(data, camera="view")
        pixels = renderer.render()
        vendor = GL.glGetString(GL.GL_VENDOR) or b""
        if b"NVIDIA" not in vendor.upper() or pixels.shape != (64, 64, 3) or np.ptp(pixels) == 0:
            raise RuntimeError(f"{role}: failed to render a nonuniform RGB frame with NVIDIA EGL ({vendor!r})")
        print(f"{role}: MuJoCo {mujoco.__version__}, 64x64 RGB, {GL.glGetString(GL.GL_RENDERER)!r}")


if __name__ == "__main__":
    role = sys.argv[1]
    if role in ("annotation", "transfer"):
        check_cuda(role)
    if role in ("transfer", "plus"):
        check_renderer(role)
