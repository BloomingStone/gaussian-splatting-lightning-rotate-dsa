from typing import cast, override
from dataclasses import dataclass

import torch

from ..models.xray_coronary_gaussian import XrayCoronaryGaussianModel

from ..cameras import Camera
from ..deform_models import GSParam
from ..deform_models.deform_with_flow import DeformsWithFlow, DeformWithFlowConfig, DeformWithFlowModel
from ..visualizers import FloatColormapVisualizer, ColorMapName

from .deformabel_xray_renderer import (
    DeformableRendererOptimizationConfig,
    CoronaryDeformableXrayRenderer,
    XrayRendererOuputs,
    ImgT,
    MetaT,
)

@dataclass
class DeformableXrayRendererWithFlowConfig(DeformableRendererOptimizationConfig):
    density_ramp_steps: int = 2000   # number of steps to ramp up the density for the flow deforms. This is to stabilize the training in the early stage when the flow deforms are not well trained. If set to 0, there will be no ramping and the full density will be applied from the beginning.

class DeformableXrayRendererWithFlow(CoronaryDeformableXrayRenderer):
    deform_model: DeformWithFlowModel   # type: ignore
    
    @override
    def __init__(
        self,
        optimization_config: DeformableXrayRendererWithFlowConfig,
        deform_model_config: DeformWithFlowConfig,
    ):
        super().__init__(optimization_config, deform_model_config)
        self.deform_model_config = deform_model_config
        self.optimization_config = optimization_config

    @override
    def before_training_step(self, step: int, module) -> None:
        # Forward the current training step to the deform model so it can
        # update coarse-to-fine hashgrid level gates (no-op if disabled).
        if hasattr(self.deform_model, "set_step"):
            self.deform_model.set_step(step)

    @override
    def forward(
        self,
        viewpoint_camera: Camera,
        pc,
        bg_color: torch.Tensor,
        scaling_modifier=1.0,
        render_types: list|None = None,
        **kwargs,
    ) -> XrayRendererOuputs:
        pc = cast(XrayCoronaryGaussianModel, pc)
        gs = GSParam(
            xyz=pc.get_means().detach(),
            rotation=pc.get_rotations().detach(),
            scaling=pc.get_scales().detach(),
            density=pc.get_density().detach(),
        )
        
        time = viewpoint_camera.time.unsqueeze(0).expand(gs.xyz.shape[0], -1)
        phase = viewpoint_camera.phase.unsqueeze(0).expand(gs.xyz.shape[0], -1)
        deforms: DeformsWithFlow = self.deform_model(gs.xyz.detach(), time.detach(), phase.detach(), density=gs.density)
        gs = self.deform_model.deform(gs, deforms)
        gray_image, meta_whole = self._render(viewpoint_camera, gs)

        viewspace_points = meta_whole["viewspace_points"]
        radii = meta_whole["radii"]
        visibility_filter = radii > 0
        
        mask = (gs.density > torch.quantile(gs.density, 0.90)).squeeze()
        if not torch.any(mask):
            mask = torch.ones_like(mask, dtype=torch.bool)
        
        deforms_mean = pc.deforms_recorder.get_deforms_mean()
        deforms_var = pc.deforms_recorder.get_deforms_var()
        
        assert "d_density" in deforms_mean and "d_density" in deforms_var, "DeformsMARecoder does not have d_density component."
        # use mean + 2*std as the uncertainty-aware density, which is roughly the upper bound of density with 95% confidence if 
        # we assume the deforms follow a normal distribution. 
        # This is to avoid under-estimate the density for points with high uncertainty.
        if getattr(self.deform_model_config, "enable_flow", True):
            if getattr(self.deform_model_config, "flow_multiplicative", False):
                # multiplicative flow: gs.density is already rho_static * m
                # (current-frame coronary density), use it directly.
                coronary_density = gs.density[mask]
            else:
                # additive flow: d_density is a density increment; use mean+2*std
                # as the uncertainty-aware flow-strength upper bound.
                d_density_upper = deforms_mean["d_density"].abs() + 2 * deforms_var["d_density"].sqrt()
                coronary_density = d_density_upper[mask]
        else:
            # stage 1 (motion-only): no flow, visualize the reconstructed static coronary
            coronary_density = gs.density[mask]
        gray_coronary, _ = self._render(
            viewpoint_camera,
            GSParam(
                xyz=gs.xyz[mask],
                rotation=gs.rotation[mask],
                scaling=gs.scaling[mask],
                density=coronary_density,
            )
        )
        
        
        return XrayRendererOuputs(
            images={
                ImgT.GRAY: (gray_image, FloatColormapVisualizer(ColorMapName.GRAY)),
                ImgT.CORONARY: (gray_coronary, FloatColormapVisualizer(ColorMapName.GRAY)),
            },
            meta={
                MetaT.VIEWSPACE_POINTS: viewspace_points,
                MetaT.VISIBILITY_FILTER: visibility_filter,
                MetaT.RADII: radii,
                MetaT.DEFORMS_MEAN: deforms_mean,
                MetaT.DEFORMS_VAR: deforms_var,
                MetaT.DEFORMS: deforms,
                MetaT.TIME: viewpoint_camera.time,
                MetaT.MASK: mask,
                MetaT.REGULARIZATION: self.deform_model.get_last_regularization() if hasattr(self.deform_model, "get_last_regularization") else None,
            },
            is_warm_up=False
        )

    
    def training_forward(
        self, 
        step: int, 
        module, 
        viewpoint_camera: Camera, 
        pc,
        bg_color: torch.Tensor,
        render_types: list|None = None,
        **kwargs
    )-> XrayRendererOuputs:
        pc = cast(XrayCoronaryGaussianModel, pc)
        # clone properties
        gs = GSParam(
            xyz=pc.get_means(),
            rotation=pc.get_rotations(),
            scaling=pc.get_scales(),
            density=pc.get_density(),
        )

        N = gs.xyz.shape[0]
        time = viewpoint_camera.time.unsqueeze(0).expand(N, -1)
        phase = viewpoint_camera.phase.unsqueeze(0).expand(N, -1)
        
        if self.optimization_config.enable_ast:     # add AST noise
            time_interval = 1 / ((step % self.train_set_length) + 1)
            ast_noise = torch.randn(1, 1, device=gs.xyz.device).expand(N, -1) * time_interval * self.smooth_term(step)
            time = time + ast_noise
            phase = phase + ast_noise
        
        deforms = self.deform_model(gs.xyz.detach(), time.detach(), phase.detach(), density=gs.density)
        
        # apply density amplitude ramp for models that output d_density (with_flow)
        ramp_steps = self.optimization_config.density_ramp_steps
        warm_up = self.optimization_config.warm_up
        if ramp_steps > 0:
            alpha = float(max(0.0, min(1.0, (step - warm_up) / ramp_steps)))
        else:
            alpha = 1.0
        if hasattr(deforms, "d_density"):
            try:
                if getattr(self.deform_model.cfg, "flow_multiplicative", False):
                    # multiplicative: ramp m from 1 (fully filled) towards its
                    # learned value as alpha goes 0 -> 1.
                    deforms.d_density = 1.0 + (deforms.d_density - 1.0) * alpha
                else:
                    deforms.d_density = deforms.d_density * alpha
            except Exception:
                pass

        if step > self.optimization_config.warm_up:
            # update means3D, rotation, scales
            gs = self.deform_model.deform(gs, deforms)
            deforms_mean, deforms_var = pc.deforms_recorder.update(deforms)
        else:
            deforms_mean = pc.deforms_recorder.get_deforms_mean()
            deforms_var = pc.deforms_recorder.get_deforms_var()

        gray_image, meta_whole = self._render(viewpoint_camera, gs)

        viewspace_points = meta_whole["viewspace_points"]
        radii = meta_whole["radii"]
        visibility_filter = radii > 0
        
        return XrayRendererOuputs(
            images={
                ImgT.GRAY: (gray_image, FloatColormapVisualizer(ColorMapName.GRAY)),
            },
            meta={
                MetaT.VIEWSPACE_POINTS: viewspace_points,
                MetaT.VISIBILITY_FILTER: visibility_filter,
                MetaT.RADII: radii,
                MetaT.DEFORMS_MEAN: deforms_mean,
                MetaT.DEFORMS_VAR: deforms_var,
                MetaT.DEFORMS: deforms,
                MetaT.TIME: viewpoint_camera.time,
                MetaT.REGULARIZATION: self.deform_model.get_last_regularization() if hasattr(self.deform_model, "get_last_regularization") else None,
            },
            is_warm_up=viewpoint_camera.time.item() <= self.optimization_config.warm_up
        )