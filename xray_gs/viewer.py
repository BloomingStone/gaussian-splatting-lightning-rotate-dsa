"""独立的 viser 网页可视化：直接围绕 ``Trainer`` 的模型渲染 X 射线图。

与旧 ``internal/web_viewer`` 的区别：
* 不依赖 Lightning、``GaussianModel``、``Renderer`` 抽象层；
* 渲染输出只有灰度 X 射线强度（+ 可选色图），没有 rgb/normal/feature 多输出分支；
* 相机直接取自 ``meta``，无需 ``cameras.json``。

用法::

    from xray_gs.viewer import launch_viewer
    launch_viewer("outputs/xray_gs/example_grids_stage1", port=8080)
"""

from __future__ import annotations

import threading
import time
import traceback
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import torch
import viser
import viser.transforms as vtf
from torch import Tensor

from .config import TrainConfig, load_config
from .core.deform import apply_deform
from .core.renderer import render
from .data.cameras import Camera, Cameras, build_cameras
from .trainer import Trainer


def fov2focal(fov: float, size: int) -> float:
    """视场角（弧度）→ 焦距（像素）。"""
    return (size * 0.5) / float(np.tan(fov * 0.5))


# ---------------------------------------------------------------------------
# 渲染适配
# ---------------------------------------------------------------------------
class XRayRenderer:
    """把 ``Trainer`` 的模型 + 形变场渲染成可显示的灰度图。"""

    def __init__(self, trainer: Trainer, background: float = 0.0):
        self.trainer = trainer
        self.background = background
        self.max_clamp = 0.0          # 0 = 不裁剪，按图像最大值归一化
        self.colormap: str = "gray"

    @torch.no_grad()
    def render_gray(self, camera: Camera, scaling_modifier: float = 1.0) -> Tensor:
        """渲染单张相机 → ``(H, W)`` 强度图（未归一化）。"""
        t = self.trainer
        n = t.gaussians.n_gaussians
        device = t.device
        time_v = camera.time.reshape(1).to(device)
        phase_v = camera.phase.reshape(1).to(device)

        xyz = t.gaussians.get_means()
        deforms = t.deform(xyz.detach(), time_v.expand(n, -1), phase_v.expand(n, -1))
        nx, ns, nr, nd = apply_deform(
            xyz, t.gaussians.get_scales(), t.gaussians.get_rotations(),
            t.gaussians.get_density(), deforms, t.cfg.deform.flow_multiplicative)
        if scaling_modifier != 1.0:
            ns = ns * scaling_modifier
        out = render(nx, ns, nr, nd, camera)
        return out["gray_image"].reshape(
            int(camera.height.item()), int(camera.width.item()))

    @torch.no_grad()
    def get_outputs(self, camera: Camera, scaling_modifier: float = 1.0) -> Tensor:
        """渲染并转成 ``(3, H, W)``，值域 ``[0, 1]``。"""
        gray = self.render_gray(camera, scaling_modifier).clamp(min=0.0)
        peak = float(gray.max())
        if self.max_clamp > 0:
            scale = self.max_clamp
        else:
            scale = peak if peak > 0 else 1.0
        img = (gray / scale).clamp(0.0, 1.0)

        rgb = self._colormap(img)
        if self.background > 0.0:
            rgb = rgb * img.unsqueeze(0) + self.background * (1.0 - img.unsqueeze(0))
        return rgb.clamp(0.0, 1.0)

    def _colormap(self, img: Tensor) -> Tensor:
        """标量图 → ``(3, H, W)``。支持 gray / turbo / viridis / hot。"""
        if self.colormap == "gray":
            return img.unsqueeze(0).repeat(3, 1, 1)
        try:
            import matplotlib
            cmap = matplotlib.colormaps[self.colormap]
        except Exception:
            return img.unsqueeze(0).repeat(3, 1, 1)
        arr = cmap(img.detach().cpu().numpy())[..., :3]
        return torch.from_numpy(arr).permute(2, 0, 1).float().to(img.device)

    # -- GUI ----------------------------------------------------------
    def setup_options(self, viewer: "XRayViewer", server: viser.ViserServer) -> None:
        with server.gui.add_folder("Display"):
            max_clamp = server.gui.add_number(
                "Max clamp", initial_value=0.0, min=0.0, step=0.005,
                hint="0 = 按当前图像最大值归一化")
            cmap = server.gui.add_dropdown(
                "Color map", options=("gray", "turbo", "viridis", "hot"),
                initial_value=self.colormap)

            @max_clamp.on_update
            @cmap.on_update
            def _(_) -> None:
                self.max_clamp = float(max_clamp.value)
                self.colormap = str(cmap.value)
                viewer.rerender_for_all_client()


# ---------------------------------------------------------------------------
# 客户端渲染线程
# ---------------------------------------------------------------------------
class _ClientThread(threading.Thread):
    def __init__(self, viewer: "XRayViewer", client: viser.ClientHandle):
        super().__init__(daemon=True)
        self.viewer = viewer
        self.client = client
        self.trigger = threading.Event()
        self.stop_client = False
        self.last_camera: Optional[viser.CameraHandle] = None
        self.state = "low"

        client.camera.up_direction = viewer.up_direction
        if viewer.default_camera_position is not None:
            client.camera.position = np.asarray(viewer.default_camera_position)
            client.camera.look_at = np.asarray(viewer.default_camera_look_at)

        @client.camera.on_update
        def _(cam: viser.CameraHandle) -> None:
            with self.client.atomic():
                self.last_camera = cam
                self.state = "low"
                self.trigger.set()

    @staticmethod
    def get_camera(camera: viser.CameraHandle, image_size: int,
                   time_value: float, phase_value: float) -> Camera:
        """viser 相机 → 渲染用 ``Camera``（相机中心固定在原点附近）。"""
        height = image_size
        width = int(height * camera.aspect)
        if width > image_size:
            width = image_size
            height = int(width / camera.aspect)

        R_v = vtf.SO3(wxyz=camera.wxyz) @ vtf.SO3.from_x_radians(np.pi)
        c2w = torch.eye(4, dtype=torch.float64)
        c2w[:3, :3] = torch.tensor(R_v.as_matrix())
        c2w[:3, 3] = torch.tensor(camera.position, dtype=torch.float64)
        # OpenGL（Y 上 / Z 后）→ COLMAP（Y 下 / Z 前）
        c2w[:3, 1:3] *= -1

        w2c = torch.linalg.inv(c2w)
        fx = fov2focal(camera.fov, max(width, height))
        return Cameras.build(
            idx=torch.tensor([0], dtype=torch.int),
            R=w2c[:3, :3].float().unsqueeze(0),
            T=w2c[:3, 3].float().unsqueeze(0),
            fx=torch.tensor([fx]),
            fy=torch.tensor([fx]),
            cx=torch.tensor([width // 2], dtype=torch.float),
            cy=torch.tensor([height // 2], dtype=torch.float),
            width=torch.tensor([width], dtype=torch.float),
            height=torch.tensor([height], dtype=torch.float),
            znear=0.01,
            zfar=1e5,
            time=torch.tensor([time_value], dtype=torch.float),
            phase=torch.tensor([phase_value], dtype=torch.float),
        )[0]

    def _render_and_send(self) -> None:
        viewer = self.viewer
        max_res, quality = (
            (viewer.max_res_moving, viewer.jpeg_quality_moving) if self.state == "low"
            else (viewer.max_res_static, viewer.jpeg_quality_static))
        camera = self.get_camera(self.client.camera, int(max_res),
                                 viewer.time_slider, viewer.phase_slider)
        camera = camera.to(viewer.device)
        try:
            image = viewer.renderer.get_outputs(
                camera, scaling_modifier=viewer.scaling_modifier)
            image = image.permute(1, 2, 0).cpu().numpy()
        except Exception:
            traceback.print_exc()
            return
        self.client.set_background_image(
            image, format=viewer.image_format, jpeg_quality=int(quality))

    def run(self) -> None:
        while True:
            got = self.trigger.wait(0.2)
            if self.stop_client:
                break
            if not got:
                if self.last_camera is None or self.state == "high":
                    continue
                self.state = "high"   # 静止后切高分辨率
            self.trigger.clear()
            try:
                self._render_and_send()
            except Exception:
                traceback.print_exc()
                break

    def stop(self) -> None:
        self.stop_client = True


# ---------------------------------------------------------------------------
# Viewer
# ---------------------------------------------------------------------------
@dataclass
class ViewerConfig:
    host: str = "0.0.0.0"
    port: int = 8080
    image_format: Literal["jpeg", "png"] = "jpeg"
    up_direction: tuple[float, float, float] = (0.0, 0.0, 1.0)
    max_res_moving: int = 1280
    max_res_static: int = 1920
    jpeg_quality_moving: int = 60
    jpeg_quality_static: int = 100
    show_cameras: bool = True
    output_dir: str = "outputs/viewer"


class XRayViewer:
    """围绕单个 :class:`Trainer` 的网页查看器。"""

    def __init__(self, trainer: Trainer, config: Optional[ViewerConfig] = None):
        self.trainer = trainer
        self.config = config or ViewerConfig()
        self.device = trainer.device
        self.renderer = XRayRenderer(trainer)

        self.up_direction = np.asarray(self.config.up_direction, dtype=np.float32)
        self.image_format = self.config.image_format
        self.max_res_moving = self.config.max_res_moving
        self.max_res_static = self.config.max_res_static
        self.jpeg_quality_moving = self.config.jpeg_quality_moving
        self.jpeg_quality_static = self.config.jpeg_quality_static
        self.scaling_modifier = 1.0
        self.time_slider = 0.5
        self.phase_slider = 0.0

        # 训练相机（来自 meta）
        self.cameras: Cameras = build_cameras(trainer.meta)
        centers = self.cameras.camera_center.cpu().numpy()
        self._centers = centers
        self._frustum_scale = max(
            float(np.linalg.norm(centers.max(0) - centers.min(0))) * 0.02, 1e-3)

        mid = centers.mean(0)
        self.default_camera_position = tuple(float(x) for x in mid + np.array([0.0, -1.0, 0.3]) * self._frustum_scale * 40)
        self.default_camera_look_at = tuple(float(x) for x in mid)

        self.clients: dict[int, _ClientThread] = {}
        self._frustum_handles: list = []
        self._save_index = 0
        self._camera_index = 0

    # -- 重渲染 --------------------------------------------------------
    def rerender_for_client(self, client_id: int) -> None:
        thread = self.clients.get(client_id)
        if thread is not None:
            thread.state = "low"
            thread.trigger.set()

    def rerender_for_all_client(self) -> None:
        for cid in list(self.clients):
            self.rerender_for_client(cid)

    # -- 相机 frustum --------------------------------------------------
    def add_cameras_to_scene(self, server: viser.ViserServer, visible: bool = True) -> None:
        step = max(1, len(self.cameras) // 60)     # 最多画 60 个，避免刷屏
        for i in range(0, len(self.cameras), step):
            cam = self.cameras[i]
            # world_to_camera 存的是转置形式，先转回来再求逆得到相机位姿
            w2c = cam.world_to_camera.transpose(-1, -2)
            c2w = torch.linalg.inv(w2c.double()).float().cpu().numpy()
            pos = c2w[:3, 3]
            wxyz = vtf.SO3.from_matrix(c2w[:3, :3]).wxyz
            fov = float(cam.fov_y.item())
            handle = server.scene.add_camera_frustum(
                name=f"/cameras/{i:04d}",
                fov=fov,
                aspect=float(cam.width / cam.height),
                scale=self._frustum_scale,
                color=(255, 165, 0),
                position=pos,
                wxyz=wxyz,
                visible=visible,
            )
            self._frustum_handles.append(handle)

    def _set_cameras_visible(self, visible: bool) -> None:
        for h in self._frustum_handles:
            h.visible = visible

    def _jump_to_camera(self, index: int) -> None:
        if not (0 <= index < len(self.cameras)):
            return
        cam = self.cameras[index]
        pos = cam.camera_center.cpu().numpy()
        for thread in self.clients.values():
            thread.client.camera.position = pos
            thread.client.camera.look_at = np.zeros(3)
        # 同步时间/相位滑条
        self.time_slider = float(cam.time.item())
        self.phase_slider = float(cam.phase.item())
        if hasattr(self, "_time_slider_gui"):
            self._time_slider_gui.value = self.time_slider
            self._phase_slider_gui.value = self.phase_slider
        self.rerender_for_all_client()

    # -- 保存 ----------------------------------------------------------
    def save_frame(self) -> None:
        usable = [c for c in self.clients.values() if c.last_camera is not None]
        if usable:
            camera = _ClientThread.get_camera(
                usable[0].last_camera, self.max_res_static,
                self.time_slider, self.phase_slider).to(self.device)
        else:
            camera = self.cameras[self._camera_index].to(self.device)
        with torch.no_grad():
            image = self.renderer.get_outputs(camera, self.scaling_modifier)
        out = f"{self.config.output_dir}/viewer_frame_{self._save_index:04d}.png"
        self._save_index += 1
        import os

        os.makedirs(self.config.output_dir, exist_ok=True)
        try:
            import torchvision
            torchvision.utils.save_image(image.cpu(), out)
            print(f"[viewer] saved {out}")
        except Exception:
            import imageio.v2 as imageio
            arr = (image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            imageio.imwrite(out, arr)
            print(f"[viewer] saved {out}")

    # -- GUI -----------------------------------------------------------
    def _setup_gui(self, server: viser.ViserServer) -> None:
        with server.gui.add_folder("Render"):
            self.renderer.setup_options(self, server)
            scaling = server.gui.add_slider(
                "Scaling", min=0.01, max=3.0, step=0.01, initial_value=1.0)

            @scaling.on_update
            def _(_) -> None:
                self.scaling_modifier = float(scaling.value)
                self.rerender_for_all_client()

        with server.gui.add_folder("Time"):
            t_max = max(float(self.cameras.time.max()), 1e-6)
            self._time_slider_gui = server.gui.add_slider(
                "Time", min=0.0, max=t_max, step=0.001, initial_value=self.time_slider)
            self._phase_slider_gui = server.gui.add_slider(
                "Phase", min=0.0, max=1.0, step=0.001, initial_value=self.phase_slider)

            @self._time_slider_gui.on_update
            @self._phase_slider_gui.on_update
            def _(_) -> None:
                self.time_slider = float(self._time_slider_gui.value)
                self.phase_slider = float(self._phase_slider_gui.value)
                self.rerender_for_all_client()

        with server.gui.add_folder("Camera"):
            index = server.gui.add_slider(
                "Index", min=0, max=len(self.cameras) - 1, step=1, initial_value=0)
            jump = server.gui.add_button("Jump to camera")
            show = server.gui.add_checkbox(
                "Show frustums", initial_value=bool(self.config.show_cameras))

            @index.on_update
            def _(_) -> None:
                self._camera_index = int(index.value)

            @jump.on_click
            def _(_) -> None:
                self._camera_index = int(index.value)
                self._jump_to_camera(self._camera_index)

            @show.on_update
            def _(_) -> None:
                self._set_cameras_visible(bool(show.value))

        with server.gui.add_folder("Scene"):
            up = server.gui.add_dropdown(
                "Up direction", options=("+Z (SI)", "+Y (AP)"), initial_value="+Z (SI)")
            save = server.gui.add_button("Save frame")

            @up.on_update
            def _(_) -> None:
                d = (0.0, 0.0, 1.0) if str(up.value).startswith("+Z") else (0.0, 1.0, 0.0)
                self.up_direction = np.asarray(d, dtype=np.float32)
                server.scene.set_up_direction(self.up_direction)

            @save.on_click
            def _(_) -> None:
                self.save_frame()

    # -- 启动 ----------------------------------------------------------
    def start(self, block: bool = True) -> viser.ViserServer:
        server = viser.ViserServer(host=self.config.host, port=self.config.port)
        self._server = server
        server.scene.set_up_direction(self.up_direction)
        server.gui.configure_theme(control_layout="collapsible", show_logo=False)

        if self.config.show_cameras:
            self.add_cameras_to_scene(server, visible=True)

        tabs = server.gui.add_tab_group()
        with tabs.add_tab("General"):
            self._setup_gui(server)

        def _new(client: viser.ClientHandle) -> None:
            thread = _ClientThread(self, client)
            self.clients[client.client_id] = thread
            thread.start()

        def _gone(client: viser.ClientHandle) -> None:
            thread = self.clients.pop(client.client_id, None)
            if thread is not None:
                thread.stop()

        server.on_client_connect(_new)
        server.on_client_disconnect(_gone)
        print(f"[viewer] http://{self.config.host}:{self.config.port}")

        if block:
            while True:
                time.sleep(999)
        return server


def launch_viewer(ckpt_or_dir: str, config: Optional[str] = None, port: int = 8080,
                  host: str = "0.0.0.0", block: bool = True) -> viser.ViserServer:
    """从 checkpoint（或含 ``run_config.yaml`` 的目录）启动查看器。"""
    from pathlib import Path

    p = Path(ckpt_or_dir)
    cfg_path = config
    if cfg_path is None:
        candidate = p / "run_config.yaml" if p.is_dir() else p.parent / "run_config.yaml"
        if not candidate.is_file():
            raise FileNotFoundError(
                f"未找到 {candidate}，请用 --config 指定训练配置")
        cfg_path = str(candidate)
    cfg: TrainConfig = load_config(cfg_path)
    cfg.init_from = str(p)
    trainer = Trainer(cfg)
    viewer = XRayViewer(trainer, ViewerConfig(port=port, host=host))
    return viewer.start(block=block)
