# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import shutil
import warnings
from typing import Any

import numpy as np
import warp as wp

import newton

from ..core.types import override
from ..utils.texture import compute_texture_hash, load_texture, normalize_texture

try:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdUtils, Vt
except ImportError:
    Gf = Sdf = Usd = UsdGeom = UsdShade = UsdUtils = Vt = None

from .viewer import ViewerBase


# transforms a cylinder such that it connects the two points pos0, pos1
def _compute_segment_xform(pos0, pos1):
    mid = (pos0 + pos1) * 0.5
    height = (pos1 - pos0).GetLength()

    dir = (pos1 - pos0) / height

    rot = Gf.Rotation()
    rot.SetRotateInto((0.0, 0.0, 1.0), Gf.Vec3d(dir))

    scale = Gf.Vec3f(1.0, 1.0, height)

    return (mid, Gf.Quath(rot.GetQuat()), scale)


def _usd_add_xform(prim):
    prim = UsdGeom.Xform(prim)
    prim.ClearXformOpOrder()

    prim.AddTranslateOp()
    prim.AddOrientOp()
    prim.AddScaleOp()


def _usd_set_xform(
    xform,
    pos: tuple | None = None,
    rot: tuple | None = None,
    scale: tuple | None = None,
    time: float = 0.0,
):
    xform = UsdGeom.Xform(xform)

    xform_ops = xform.GetOrderedXformOps()

    if pos is not None:
        xform_ops[0].Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])), time)
    if rot is not None:
        xform_ops[1].Set(Gf.Quatf(float(rot[3]), float(rot[0]), float(rot[1]), float(rot[2])), time)
    if scale is not None:
        xform_ops[2].Set(Gf.Vec3d(float(scale[0]), float(scale[1]), float(scale[2])), time)


class ViewerUSD(ViewerBase):
    """
    USD viewer backend for Newton physics simulations.

    This backend creates a USD stage and manages mesh prototypes and instanced rendering
    using PointInstancers. It supports time-sampled transforms for efficient playback
    and visualization of simulation data.
    """

    def __init__(
        self,
        output_path: str,
        fps: int = 60,
        up_axis: str = "Z",
        num_frames: int | None = 100,
        scaling: float = 1.0,
        streaming: bool = False,
        clip_max_bytes: int = 3 * 1024**3,
        clip_max_frames: int | None = None,
    ):
        """
        Initialize the USD viewer backend for Newton physics simulations.

        Args:
            output_path: Path to the output USD file.
            fps: Frames per second for time sampling. Default is 60.
            up_axis: USD up axis, either 'Y' or 'Z'. Default is 'Z'.
            num_frames: Maximum number of frames to record. Default is 100. If None, recording is unlimited.
            scaling: Uniform scaling applied to the scene root. Default is 1.0.
            streaming: When True, write frames to sidecar clip layers and stitch value clips on close.
            clip_max_bytes: Target maximum on-disk size per clip batch when streaming (default 3 GiB).
            clip_max_frames: Optional hard cap on frames per clip batch (overrides byte calibration when lower).

        Raises:
            ImportError: If the usd-core package is not installed.
        """
        if Usd is None:
            raise ImportError("usd-core package is required for ViewerUSD. Install with: pip install usd-core")

        super().__init__()

        self.output_path = os.path.abspath(output_path)
        self.fps = fps
        self.up_axis = up_axis
        self.num_frames = num_frames
        self._scaling = float(scaling)
        self._streaming = bool(streaming)
        self._clip_max_bytes = int(clip_max_bytes)
        self._clip_max_frames = int(clip_max_frames) if clip_max_frames is not None else None
        self._root_stage = None
        self._frame_stage = None
        self._clip_paths: list[str] = []
        self._clip_prim_types: dict[str, str] = {}
        self._batch_start_indices: list[int] = []
        self._batch_frame_counts: list[int] = []
        self._clips_dir = ""
        self._static_mesh_names: set[str] = set()
        self._static_mesh_has_texture: dict[str, bool] = {}
        self._batch_clip_path: str | None = None
        self._batch_frames_in_clip = 0
        self._batch_frames_target: int | None = None
        self._batch_calibration_step = 0
        self._batch_seed_bytes = 0
        self._batch_bytes_per_frame = 0.0

        # Create USD stage. If this output path is already registered in the
        # current process, reuse and clear the existing layer instead of
        # calling CreateNew() again (which raises for duplicate identifiers).
        existing_layer = Sdf.Layer.Find(self.output_path)
        if existing_layer is not None:
            existing_layer.Clear()
            self.stage = Usd.Stage.Open(existing_layer)
        else:
            self.stage = Usd.Stage.CreateNew(self.output_path)
        self._root_stage = self.stage
        self._configure_stage_metadata(self.stage)

        UsdGeom.SetStageUpAxis(self.stage, self._up_axis_token())
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)

        self.root = UsdGeom.Xform.Define(self.stage, "/root")
        self._apply_root_scaling(self.stage, self._scaling)
        self.stage.SetDefaultPrim(self.root.GetPrim())

        if self._streaming:
            output_dir = os.path.dirname(self.output_path)
            stem = os.path.splitext(os.path.basename(self.output_path))[0]
            self._clips_dir = os.path.join(output_dir, f"{stem}.clips")
            os.makedirs(self._clips_dir, exist_ok=True)

        # Track meshes and instancers
        self._meshes = {}  # mesh_name -> UsdGeom.Mesh
        self._mesh_materials: dict[str, UsdShade.Material] = {}
        self._mesh_has_texture: dict[str, bool] = {}
        self._texture_asset_paths: dict[int, str] = {}
        self._instancers = {}  # instancer_name -> UsdGeomPointInstancer
        self._points = {}  # point_name -> UsdGeomPoints

        # Track current frame
        self._frame_index = 0
        self._frame_count = 0

        self.set_model(None)

    @override
    def begin_frame(self, time: float):
        """
        Begin a new frame at the given simulation time.

        Args:
            time: The simulation time for the new frame.
        """
        super().begin_frame(time)
        self._frame_index = int(time * self.fps)
        self._frame_count += 1

        if self._streaming:
            self._begin_streaming_frame()
            return

        # Update stage end time if needed
        if self._frame_index > self.stage.GetEndTimeCode():
            self.stage.SetEndTimeCode(self._frame_index)

    @override
    def end_frame(self):
        """
        End the current frame.

        This method is a placeholder for any end-of-frame logic required by the backend.
        """
        if self._streaming:
            self._end_streaming_frame()

    @override
    def is_running(self):
        """
        Check if the viewer is still running.

        Returns:
            bool: False if the frame limit is exceeded, True otherwise.
        """
        if self.num_frames is not None:
            return self._frame_count < self.num_frames
        return True

    @override
    def close(self):
        """
        Finalize and save the USD stage.

        This should be called when all logging is complete to ensure the USD file is written.
        """
        if self._root_stage is None:
            return

        if self._streaming:
            if self._frame_stage is not None:
                self._finish_current_batch()
            self._finalize_streaming_clips()
            self.stage = self._root_stage

        self._root_stage.GetRootLayer().Save()
        self.stage = None
        self._root_stage = None

        if self.output_path:
            textures_dir = self._textures_directory()
            texture_count = len(os.listdir(textures_dir)) if os.path.isdir(textures_dir) else 0
            print(f"USD output saved in: {os.path.abspath(self.output_path)}")
            if self._streaming and self._clips_dir:
                print(f"USD clip sidecar: {os.path.abspath(self._clips_dir)} ({len(self._clip_paths)} clips).")
            if texture_count > 0:
                print(
                    f"USD texture sidecar: {os.path.abspath(textures_dir)} ({texture_count} files). "
                    "Keep this folder next to the USD file for Isaac Sim."
                )

    def _get_path(self, name):
        # Handle both absolute and relative paths correctly
        if name.startswith("/"):
            return "/root" + name
        else:
            return "/root/" + name

    def _up_axis_token(self):
        """Return the USD up-axis token configured for this viewer."""
        return {
            "X": UsdGeom.Tokens.x,
            "Y": UsdGeom.Tokens.y,
            "Z": UsdGeom.Tokens.z,
        }[self.up_axis.strip().upper()]

    def _configure_stage_metadata(self, stage: Usd.Stage) -> None:
        """Apply shared timeline metadata to a USD stage."""
        stage.SetTimeCodesPerSecond(self.fps)
        stage.SetFramesPerSecond(self.fps)
        stage.SetStartTimeCode(0)

    def _apply_root_scaling(self, stage: Usd.Stage, scaling: float) -> None:
        """Apply uniform scaling to a stage's `/root` xform."""
        root = UsdGeom.Xform.Get(stage, "/root")
        if not root:
            root = UsdGeom.Xform.Define(stage, "/root")
        root.ClearXformOpOrder()
        scale_op = root.AddScaleOp()
        scale_op.Set(Gf.Vec3d(float(scaling), float(scaling), float(scaling)), 0.0)

    def _reset_frame_caches(self) -> None:
        """Drop per-frame prim caches so the next clip starts from a clean slate."""
        self._meshes = {}
        self._mesh_materials = {}
        self._instancers = {}
        self._points = {}

    def _seed_frame_stage_from_root_meshes(self) -> None:
        """Copy static mesh prototypes from the root stage into the active clip."""
        if not self._streaming or self._frame_stage is None or not self._static_mesh_names:
            return

        root_layer = self._root_stage.GetRootLayer()
        frame_layer = self._frame_stage.GetRootLayer()

        looks_path = Sdf.Path("/root/Looks")
        if root_layer.GetPrimAtPath(looks_path):
            Sdf.CopySpec(root_layer, looks_path, frame_layer, looks_path)

        for mesh_name in sorted(self._static_mesh_names):
            mesh_path = Sdf.Path(self._get_path(mesh_name))
            if not root_layer.GetPrimAtPath(mesh_path):
                continue
            self._ensure_scopes_for_path(self._frame_stage, str(mesh_path))
            Sdf.CopySpec(root_layer, mesh_path, frame_layer, mesh_path)

            mesh_prim = UsdGeom.Mesh.Get(self._frame_stage, mesh_path)
            self._meshes[mesh_name] = mesh_prim

            material_key = self._material_key(mesh_name)
            material = UsdShade.Material.Get(self._frame_stage, f"/root/Looks/{material_key}")
            if material:
                self._mesh_materials[mesh_name] = material
            self._mesh_has_texture[mesh_name] = self._static_mesh_has_texture[mesh_name]

    def _mirror_looks_scope_to_root(self) -> None:
        """Copy the clip Looks scope onto the root stage for Isaac playback."""
        if not self._streaming or self._frame_stage is None:
            return

        clip_layer = self._frame_stage.GetRootLayer()
        root_layer = self._root_stage.GetRootLayer()
        looks_path = Sdf.Path("/root/Looks")
        if clip_layer.GetPrimAtPath(looks_path):
            Sdf.CopySpec(clip_layer, looks_path, root_layer, looks_path)

    def _mirror_prim_spec_to_root(self, prim_path: str) -> None:
        """Copy a prim spec from the active clip onto the root stage once."""
        if not self._streaming or self._frame_stage is None:
            return

        clip_layer = self._frame_stage.GetRootLayer()
        root_layer = self._root_stage.GetRootLayer()
        path = Sdf.Path(prim_path)
        if root_layer.GetPrimAtPath(path):
            return
        if clip_layer.GetPrimAtPath(path):
            self._ensure_scopes_for_path(self._root_stage, prim_path)
            Sdf.CopySpec(clip_layer, path, root_layer, path)

    def _open_new_batch(self) -> None:
        """Open a new sidecar clip layer and seed static robot meshes once."""
        batch_idx = len(self._batch_start_indices)
        clip_path = os.path.join(self._clips_dir, f"clip_batch_{batch_idx:04d}.usdc")
        clip_layer = Sdf.Layer.CreateNew(clip_path)
        self._frame_stage = Usd.Stage.Open(clip_layer)
        self._configure_stage_metadata(self._frame_stage)
        self._frame_stage.SetStartTimeCode(self._frame_index)
        self._frame_stage.SetEndTimeCode(self._frame_index)
        UsdGeom.SetStageUpAxis(self._frame_stage, self._up_axis_token())
        UsdGeom.SetStageMetersPerUnit(self._frame_stage, 1.0)
        self._apply_root_scaling(self._frame_stage, self._scaling)
        self.stage = self._frame_stage
        self._reset_frame_caches()
        self._seed_frame_stage_from_root_meshes()
        self._batch_clip_path = clip_path
        self._batch_start_indices.append(self._frame_index)
        self._batch_frames_in_clip = 0
        self._batch_frames_target = None
        self._batch_calibration_step = 0
        self._batch_seed_bytes = 0
        self._batch_bytes_per_frame = 0.0

    def _calibrate_batch_frame_budget(self) -> None:
        """Derive the frame budget for the current batch from on-disk calibration saves."""
        if self._batch_clip_path is None:
            return
        size_bytes = os.path.getsize(self._batch_clip_path)
        if self._batch_calibration_step == 0:
            self._batch_seed_bytes = size_bytes
            return

        self._batch_bytes_per_frame = max(1.0, float(size_bytes - self._batch_seed_bytes))
        frames_budget = int((self._clip_max_bytes - self._batch_seed_bytes) / self._batch_bytes_per_frame * 0.95)
        frames_budget = max(self._batch_frames_in_clip, frames_budget)
        if self._clip_max_frames is not None:
            frames_budget = min(frames_budget, self._clip_max_frames)
        self._batch_frames_target = frames_budget

    def _finish_current_batch(self) -> None:
        """Save the active clip batch, register it, and return logging to the root stage."""
        if self._frame_stage is None:
            return

        frame_stage = self._frame_stage
        frame_layer = frame_stage.GetRootLayer()
        frame_layer.Save()
        clip_rel_path = os.path.relpath(frame_layer.identifier, os.path.dirname(self.output_path))
        if not self._clip_paths or self._clip_paths[-1] != clip_rel_path:
            self._clip_paths.append(clip_rel_path)
        self._batch_frame_counts.append(self._batch_frames_in_clip)

        self._clip_prim_types.update(self._collect_clip_prim_types(frame_stage))
        self._release_usd_stage(frame_stage)
        self._frame_stage = None
        self._batch_clip_path = None
        self._batch_frames_in_clip = 0
        self._batch_frames_target = None
        self._batch_calibration_step = 0
        self.stage = self._root_stage
        self._reset_frame_caches()

    def _begin_streaming_frame(self) -> None:
        """Ensure a clip batch is open for the current frame."""
        if self._frame_stage is None:
            self._open_new_batch()
        else:
            self.stage = self._frame_stage

    def _end_streaming_frame(self) -> None:
        """Append the current frame to the active clip batch and rotate when over budget."""
        if self._frame_stage is None:
            return

        frame_stage = self._frame_stage
        frame_stage.SetEndTimeCode(max(frame_stage.GetEndTimeCode(), self._frame_index))
        self._batch_frames_in_clip += 1

        if self._batch_calibration_step < 2:
            frame_stage.GetRootLayer().Save()
            self._calibrate_batch_frame_budget()
            self._batch_calibration_step += 1
        if (
            self._batch_calibration_step >= 2
            and self._batch_frames_target is not None
            and self._batch_frames_in_clip >= self._batch_frames_target
        ):
            self._finish_current_batch()
        elif self._frame_stage is not None:
            self._clip_prim_types.update(self._collect_clip_prim_types(frame_stage))

        if self._frame_index > self._root_stage.GetEndTimeCode():
            self._root_stage.SetEndTimeCode(self._frame_index)

    @staticmethod
    def _release_usd_stage(stage: Usd.Stage | None) -> None:
        """Drop a finished clip stage from the global USD stage cache."""
        if stage is None:
            return
        cache = Usd.StageCache()
        stage_id = cache.GetId(stage)
        if stage_id.IsValid():
            cache.Erase(stage_id)

    @staticmethod
    def _collect_clip_prim_types(stage: Usd.Stage) -> dict[str, str]:
        """Return animated prim paths under `/root` and their schema type names."""
        prim_types: dict[str, str] = {}
        for prim in stage.Traverse():
            prim_path = str(prim.GetPath())
            if prim_path == "/root" or not prim_path.startswith("/root/"):
                continue
            for attr in prim.GetAttributes():
                if attr.GetNumTimeSamples() > 0:
                    prim_types[prim_path] = prim.GetTypeName()
                    break
        return prim_types

    def _finalize_streaming_clips(self) -> None:
        """Wire recorded clip layers into the root stage via USD value clips."""
        if not self._clip_paths:
            return

        asset_paths = [Sdf.AssetPath(path) for path in self._clip_paths]
        if self._batch_start_indices and len(self._batch_start_indices) == len(self._clip_paths):
            clip_starts = [float(start) for start in self._batch_start_indices]
            clip_counts = (
                self._batch_frame_counts
                if len(self._batch_frame_counts) == len(self._clip_paths)
                else [1 for _ in self._clip_paths]
            )
        else:
            clip_starts = [float(i) for i in range(len(self._clip_paths))]
            clip_counts = [1 for _ in self._clip_paths]

        clip_active_pairs: list[tuple[float, float]] = []
        clip_times_pairs: list[tuple[float, float]] = []
        for clip_index, (start, frame_count) in enumerate(zip(clip_starts, clip_counts, strict=True)):
            clip_active_pairs.append((start, float(clip_index)))
            for local in range(frame_count):
                stage_time = start + float(local)
                clip_time = stage_time
                clip_times_pairs.append((stage_time, clip_time))

        clip_times = Vt.Vec2dArray(clip_times_pairs)
        clip_active = Vt.Vec2dArray(clip_active_pairs)

        for prim_path, type_name in sorted(self._clip_prim_types.items()):
            self._ensure_scopes_for_path(self._root_stage, prim_path)
            prim = self._root_stage.GetPrimAtPath(prim_path)
            if not prim.IsValid():
                prim = self._root_stage.DefinePrim(prim_path, type_name)

            clips = Usd.ClipsAPI(prim)
            clips.SetClipAssetPaths(asset_paths)
            clips.SetClipTimes(clip_times)
            clips.SetClipActive(clip_active)
            clips.SetClipPrimPath(prim_path)

        if self._frame_count > 0:
            self._root_stage.SetEndTimeCode(max(self._root_stage.GetEndTimeCode(), float(self._frame_count - 1)))

    @staticmethod
    def _material_key(mesh_name: str) -> str:
        """Return a USD-safe material identifier derived from a mesh path."""
        key = mesh_name.strip("/").replace("/", "_")
        return key or "mesh"

    def _textures_directory(self) -> str:
        """Return the sidecar directory for exported texture assets."""
        output_dir = os.path.dirname(self.output_path)
        stem = os.path.splitext(os.path.basename(self.output_path))[0]
        return os.path.join(output_dir, f"{stem}.textures")

    def _relative_texture_asset_path(self, filename: str) -> str:
        """Return a texture path relative to the output USD file."""
        textures_dir_name = os.path.basename(self._textures_directory())
        return f"{textures_dir_name}/{filename}".replace("\\", "/")

    @staticmethod
    def _usd_face_varying_st_values(uvs_np: np.ndarray, indices_np: np.ndarray) -> list:
        """Convert mesh UVs to USD texcoords indexed by face-vertex corners."""
        st_values = []
        for vertex_index in indices_np.reshape(-1):
            uv = uvs_np[int(vertex_index)]
            st_values.append(Gf.Vec2f(float(uv[0]), float(uv[1])))
        return st_values

    def _texture_sidecar_filename(self, texture: np.ndarray | str, material_key: str) -> str:
        """Return a stable sidecar filename for a texture source."""
        tex_hash = compute_texture_hash(texture)
        if isinstance(texture, str):
            base = os.path.basename(texture)
            stem, ext = os.path.splitext(base)
            ext = ext if ext else ".png"
            return f"{stem}_{tex_hash & 0xFFFFFFFF:08x}{ext}"
        return f"{material_key}_albedo.png"

    def _export_texture_asset(self, material_key: str, texture: np.ndarray | str) -> str | None:
        """Write or copy a texture into the sidecar folder and return a USD-relative path."""
        tex_hash = compute_texture_hash(texture)
        if tex_hash in self._texture_asset_paths:
            return self._texture_asset_paths[tex_hash]

        textures_dir = self._textures_directory()
        os.makedirs(textures_dir, exist_ok=True)
        filename = self._texture_sidecar_filename(texture, material_key)
        dest_path = os.path.join(textures_dir, filename)

        if isinstance(texture, str) and os.path.isfile(texture):
            shutil.copy2(texture, dest_path)
        else:
            texture_image = load_texture(texture)
            if texture_image is None:
                return None
            texture_image = normalize_texture(texture_image, require_channels=True)
            from PIL import Image

            if not filename.lower().endswith(".png"):
                filename = f"{os.path.splitext(filename)[0]}.png"
                dest_path = os.path.join(textures_dir, filename)
            Image.fromarray(texture_image).save(dest_path)

        relative_path = self._relative_texture_asset_path(filename)
        self._texture_asset_paths[tex_hash] = relative_path
        return relative_path

    def _ensure_looks_scope(self) -> None:
        """Create the Looks scope used for exported materials."""
        looks_path = "/root/Looks"
        if not self.stage.GetPrimAtPath(looks_path):
            self.stage.DefinePrim(looks_path, "Scope")

    def _ensure_mesh_uvs(
        self, mesh_prim: UsdGeom.Mesh, uvs_np: np.ndarray, indices_np: np.ndarray
    ) -> None:
        """Write face-varying UV primvars on a mesh prototype."""
        st_values = self._usd_face_varying_st_values(uvs_np, indices_np)
        primvars_api = UsdGeom.PrimvarsAPI(mesh_prim)
        st = primvars_api.GetPrimvar("st")
        if not st:
            st = primvars_api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st.SetInterpolation(UsdGeom.Tokens.faceVarying)
        st.Set(st_values)

    def _configure_uv_texture(self, material_path: str, uv_texture: UsdShade.Shader, texture_asset_path: str) -> None:
        """Configure UsdUVTexture + PrimvarReader for Omniverse/Isaac Sim preview rendering."""
        primvar_reader = UsdShade.Shader.Define(self.stage, f"{material_path}/PrimvarSt")
        primvar_reader.CreateIdAttr("UsdPrimvarReader_float2")
        primvar_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        primvar_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        uv_texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture_asset_path))
        uv_texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        uv_texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        uv_texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        uv_texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        uv_texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            primvar_reader.ConnectableAPI(), "result"
        )

    def _apply_instance_shading(self, instance, mesh_name: str) -> None:
        """Bind exported materials on an instance prim; UVs inherit from the prototype."""
        mesh_material = self._mesh_materials.get(mesh_name)
        if mesh_material is not None:
            UsdShade.MaterialBindingAPI.Apply(instance)
            UsdShade.MaterialBindingAPI(instance).Bind(mesh_material, UsdShade.Tokens.preview)

        if instance.IsA("Mesh"):
            UsdGeom.Mesh(instance).CreateDoubleSidedAttr().Set(True)

    def _ensure_mesh_material(
        self,
        mesh_name: str,
        mesh_prim: UsdGeom.Mesh,
        *,
        texture: np.ndarray | str | None,
        color: tuple[float, float, float] | None,
        roughness: float | None,
        metallic: float | None,
        has_uvs: bool,
    ) -> None:
        """Create and bind a UsdPreviewSurface material for a mesh prototype."""
        if mesh_name in self._mesh_materials:
            return

        self._ensure_looks_scope()

        material_key = self._material_key(mesh_name)
        material_path = f"/root/Looks/{material_key}"
        material = UsdShade.Material.Define(self.stage, material_path)
        shader = UsdShade.Shader.Define(self.stage, f"{material_path}/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness if roughness is not None else 0.5))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic if metallic is not None else 0.0))

        texture_asset_path = None
        if texture is not None and has_uvs:
            texture_asset_path = self._export_texture_asset(material_key, texture)

        if texture_asset_path is not None:
            uv_texture = UsdShade.Shader.Define(self.stage, f"{material_path}/DiffuseTexture")
            uv_texture.CreateIdAttr("UsdUVTexture")
            self._configure_uv_texture(material_path, uv_texture, texture_asset_path)
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                uv_texture.ConnectableAPI(), "rgb"
            )
            self._mesh_has_texture[mesh_name] = True
        else:
            if texture is not None and not has_uvs:
                warnings.warn(
                    f"Mesh {mesh_name} has a texture but no UVs; exporting solid-color material instead.",
                    stacklevel=2,
                )
            diffuse = color if color is not None else (0.8, 0.8, 0.8)
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(float(diffuse[0]), float(diffuse[1]), float(diffuse[2]))
            )
            self._mesh_has_texture[mesh_name] = False

        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh_prim.GetPrim())
        UsdShade.MaterialBindingAPI(mesh_prim.GetPrim()).Bind(material, UsdShade.Tokens.preview)
        mesh_prim.CreateDoubleSidedAttr().Set(True)

        self._mesh_materials[mesh_name] = material

    @override
    def log_mesh(
        self,
        name: str,
        points: wp.array[wp.vec3],
        indices: wp.array[wp.int32] | wp.array[wp.uint32],
        normals: wp.array[wp.vec3] | None = None,
        uvs: wp.array[wp.vec2] | None = None,
        texture: np.ndarray | str | None = None,
        hidden: bool = False,
        backface_culling: bool = True,
        color: tuple[float, float, float] | None = None,
        roughness: float | None = None,
        metallic: float | None = None,
    ):
        """
        Create a USD mesh prototype from vertex and index data.

        Args:
            name: Mesh name or Sdf.Path string.
            points: Vertex positions as a warp array of wp.vec3.
            indices: Triangle indices as a warp array of wp.uint32.
            normals: Vertex normals as a warp array of wp.vec3.
            uvs: UV coordinates as a warp array of wp.vec2.
            texture: Optional texture path/URL or image array.
            hidden: If True, mesh will be hidden.
            backface_culling: If True, enable backface culling.
            color: Optional base color as an RGB tuple with values in
                [0, 1]. Used when no texture is provided.
            roughness: Surface roughness in ``[0, 1]``. ``0`` is perfectly
                smooth, ``1`` is fully rough.
            metallic: Metallicity in ``[0, 1]``. ``0`` is dielectric, ``1``
                is metal.
        """

        # Convert warp arrays to numpy
        points_np = points.numpy().astype(np.float32)
        indices_np = indices.numpy().astype(np.uint32)

        is_new_mesh = name not in self._meshes

        if is_new_mesh:
            self._ensure_scopes_for_path(self.stage, self._get_path(name))

            mesh_prim = UsdGeom.Mesh.Define(self.stage, self._get_path(name))

            # setup topology once (do not set every frame)
            face_vertex_counts = [3] * (len(indices_np) // 3)
            mesh_prim.GetFaceVertexCountsAttr().Set(face_vertex_counts)
            mesh_prim.GetFaceVertexIndicesAttr().Set(indices_np)

            self._meshes[name] = mesh_prim
            if self._streaming:
                self._static_mesh_names.add(name)

        mesh_prim = self._meshes[name]
        mesh_prim.GetPointsAttr().Set(points_np, self._frame_index)

        # Set normals if provided
        if normals is not None:
            normals_np = normals.numpy().astype(np.float32)
            mesh_prim.GetNormalsAttr().Set(normals_np, self._frame_index)
            mesh_prim.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

        uvs_np = None
        if uvs is not None:
            uvs_np = uvs.numpy().astype(np.float32)
            if is_new_mesh and len(uvs_np) == len(points_np):
                self._ensure_mesh_uvs(mesh_prim, uvs_np, indices_np)

        if is_new_mesh:
            self._ensure_mesh_material(
                name,
                mesh_prim,
                texture=texture,
                color=color,
                roughness=roughness,
                metallic=metallic,
                has_uvs=uvs_np is not None and len(uvs_np) == len(points_np),
            )
            if self._streaming:
                self._static_mesh_has_texture[name] = self._mesh_has_texture[name]
                self._mirror_looks_scope_to_root()
                self._mirror_prim_spec_to_root(self._get_path(name))

        # how to hide the prototype mesh but not the instances in USD?
        mesh_prim.GetVisibilityAttr().Set("inherited" if not hidden else "invisible", self._frame_index)

    # log a set of instances as individual mesh prims, slower but makes it easier
    # to do post-editing of instance materials etc. default for Newton shapes
    @override
    def log_instances(
        self,
        name: str,
        mesh: str,
        xforms: wp.array[wp.transform] | None,
        scales: wp.array[wp.vec3] | None,
        colors: wp.array[wp.vec3] | None,
        materials: wp.array[wp.vec4] | None,
        hidden: bool = False,
    ):
        """
        Log a batch of mesh instances for rendering.

        Args:
            name: Unique name for the instancer.
            mesh: Name of the base mesh.
            xforms: Array of transforms.
            scales: Array of scales.
            colors: Array of colors.
            materials: Array of materials.
            hidden: Whether the instances are hidden.
        """
        # Get prototype path
        if mesh not in self._meshes:
            msg = f"Mesh prototype '{mesh}' not found for log_instances(). Call log_mesh() first."
            raise RuntimeError(msg)

        self._ensure_scopes_for_path(self.stage, self._get_path(name) + "/scope")

        if xforms is not None:
            xforms = xforms.numpy()
        else:
            xforms = np.empty((0, 7), dtype=np.float32)

        if scales is not None:
            scales = scales.numpy()
        else:
            scales = np.ones((len(xforms), 3), dtype=np.float32)

        if colors is not None:
            colors = colors.numpy()

        for i in range(len(xforms)):
            instance_path = self._get_path(name) + f"/instance_{i}"
            instance = self.stage.GetPrimAtPath(instance_path)

            if not instance:
                instance = self.stage.DefinePrim(instance_path)
                instance.GetReferences().AddInternalReference(self._get_path(mesh))

                UsdGeom.Imageable(instance).GetVisibilityAttr().Set("inherited" if not hidden else "invisible")
                _usd_add_xform(instance)
                self._apply_instance_shading(instance, mesh)
                if self._streaming:
                    self._mirror_prim_spec_to_root(instance_path)

            # update transform
            if xforms is not None:
                pos = xforms[i][:3]
                rot = xforms[i][3:7]

                _usd_set_xform(instance, pos, rot, scales[i], self._frame_index)

            # update color only when no exported material exists
            if colors is not None and mesh not in self._mesh_materials:
                primvars_api = UsdGeom.PrimvarsAPI(instance)
                display_color = primvars_api.GetPrimvar("displayColor")
                if not display_color:
                    display_color = primvars_api.CreatePrimvar(
                        "displayColor", Sdf.ValueTypeNames.Color3f, UsdGeom.Tokens.constant
                    )
                display_color.Set(colors[i], self._frame_index)

    # log a set of instances as a point instancer, faster but less flexible
    def log_instances_point_instancer(
        self,
        name: str,
        mesh: str,
        xforms: wp.array[wp.transform] | None,
        scales: wp.array[wp.vec3] | np.ndarray | None,
        colors: (
            wp.array[wp.vec3] | wp.array[wp.float32] | tuple[float, float, float] | list[float] | np.ndarray | None
        ),
        materials: wp.array[wp.vec4] | None,
    ):
        """
        Create or update a PointInstancer for mesh instances.

        Args:
            name: Instancer name or Sdf.Path string.
            mesh: Mesh prototype name (must be previously logged).
            xforms: Instance transforms as a warp array of wp.transform.
            scales: Instance scales as a warp array of wp.vec3.
            colors: Instance colors as a warp array of wp.vec3.
            materials: Instance materials as a warp array of wp.vec4.

        Raises:
            RuntimeError: If the mesh prototype is not found.
        """
        # Get prototype path
        if mesh not in self._meshes:
            msg = f"Mesh prototype '{mesh}' not found for log_instances(). Call log_mesh() first."
            raise RuntimeError(msg)

        num_instances = len(xforms)

        # Create instancer if it doesn't exist
        if name not in self._instancers:
            self._ensure_scopes_for_path(self.stage, self._get_path(name))

            instancer = UsdGeom.PointInstancer.Define(self.stage, self._get_path(name))
            instancer.CreateIdsAttr().Set(list(range(num_instances)))
            instancer.CreateProtoIndicesAttr().Set([0] * num_instances)
            UsdGeom.PrimvarsAPI(instancer).CreatePrimvar(
                "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex, 1
            )

            # Set the prototype relationship
            instancer.GetPrototypesRel().AddTarget(self._get_path(mesh))

            self._instancers[name] = instancer

        instancer = self._instancers[name]

        # Convert transforms to USD format
        if xforms is not None:
            xforms_np = xforms.numpy()

            # Extract positions from warp transforms using vectorized operations
            # Warp transform format: [x, y, z, qx, qy, qz, qw]
            positions = xforms_np[:, :3].astype(np.float32)

            # Convert quaternion format: Warp (x, y, z, w) → USD (w, (x,y,z))
            # USD expects quaternions as Gf.Quath(real, imag_vec3)
            quat_w = xforms_np[:, 6].astype(np.float32)
            quat_xyz = xforms_np[:, 3:6].astype(np.float32)

            # Create orientations list with proper USD quaternion format
            orientations = []
            for i in range(num_instances):
                quat = Gf.Quath(
                    float(quat_w[i]), Gf.Vec3h(float(quat_xyz[i, 0]), float(quat_xyz[i, 1]), float(quat_xyz[i, 2]))
                )
                orientations.append(quat)

            # Handle scales with numpy operations
            if scales is None:
                scales = np.ones((num_instances, 3), dtype=np.float32)
            elif isinstance(scales, wp.array):
                scales = scales.numpy().astype(np.float32)

            # Set attributes at current time
            instancer.GetPositionsAttr().Set(positions, self._frame_index)
            instancer.GetOrientationsAttr().Set(orientations, self._frame_index)

            if scales is not None:
                instancer.GetScalesAttr().Set(scales, self._frame_index)

            if colors is not None:
                # Promote colors to proper numpy array format
                colors_np = self._promote_colors_to_array(colors, num_instances)

                # Set color per-instance
                displayColor = UsdGeom.PrimvarsAPI(instancer).GetPrimvar("displayColor")
                displayColor.Set(colors_np, self._frame_index)

                # Explicit identity indices [0, 1, 2, ...], otherwise OV won't pick them up
                indices = Vt.IntArray(range(num_instances))
                displayColor.SetIndices(indices, self._frame_index)

    # Abstract methods that need basic implementations
    @override
    def log_lines(
        self,
        name: str,
        starts: wp.array[wp.vec3] | None,
        ends: wp.array[wp.vec3] | None,
        colors: (wp.array[wp.vec3] | wp.array[wp.float32] | tuple[float, float, float] | list[float] | None),
        width: float = 0.01,
        hidden: bool = False,
    ):
        """Debug helper to add a line list as a set of capsules

        Args:
            name: Unique name for the line batch.
            starts: The vertices of the lines (wp.array)
            ends: The vertices of the lines (wp.array)
            colors: The colors of the lines (wp.array)
            width: The width of the lines.
            hidden: Whether the lines are hidden.
        """

        if name not in self._instancers:
            self._ensure_scopes_for_path(self.stage, self._get_path(name))

            instancer = UsdGeom.PointInstancer.Define(self.stage, self._get_path(name))

            # define nested capsule prim
            instancer_capsule = UsdGeom.Capsule.Define(self.stage, instancer.GetPath().AppendChild("capsule"))
            instancer_capsule.GetRadiusAttr().Set(width)

            instancer.CreatePrototypesRel().SetTargets([instancer_capsule.GetPath()])
            UsdGeom.PrimvarsAPI(instancer).CreatePrimvar(
                "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex, 1
            )

            self._instancers[name] = instancer

        instancer = self._instancers[name]

        if starts is not None and ends is not None:
            num_lines = int(len(starts))
            if num_lines > 0:
                # bring to host
                starts = starts.numpy()
                ends = ends.numpy()

                line_positions = []
                line_rotations = []
                line_scales = []

                for i in range(num_lines):
                    pos0 = starts[i]
                    pos1 = ends[i]

                    (pos, rot, scale) = _compute_segment_xform(
                        Gf.Vec3f(float(pos0[0]), float(pos0[1]), float(pos0[2])),
                        Gf.Vec3f(float(pos1[0]), float(pos1[1]), float(pos1[2])),
                    )

                    line_positions.append(pos)
                    line_rotations.append(rot)
                    line_scales.append(scale)

                instancer.GetPositionsAttr().Set(line_positions, self._frame_index)
                instancer.GetOrientationsAttr().Set(line_rotations, self._frame_index)
                instancer.GetScalesAttr().Set(line_scales, self._frame_index)
                instancer.GetProtoIndicesAttr().Set([0] * num_lines, self._frame_index)
                instancer.CreateIdsAttr().Set(list(range(num_lines)))

                if colors is not None:
                    # Promote colors to proper numpy array format
                    colors_np = self._promote_colors_to_array(colors, num_lines)

                    # Set color per-instance
                    displayColor = UsdGeom.PrimvarsAPI(instancer).GetPrimvar("displayColor")
                    displayColor.Set(colors_np, self._frame_index)

                    # Explicit identity indices [0, 1, 2, ...], otherwise OV won't pick them up
                    indices = Vt.IntArray(range(num_lines))
                    displayColor.SetIndices(indices, self._frame_index)

        instancer.GetVisibilityAttr().Set("inherited" if not hidden else "invisible", self._frame_index)

    @override
    def log_points(
        self,
        name: str,
        points: wp.array[wp.vec3] | None,
        radii: wp.array[wp.float32] | float | None = None,
        colors: (wp.array[wp.vec3] | wp.array[wp.float32] | tuple[float, float, float] | list[float] | None) = None,
        hidden: bool = False,
    ):
        """Log points as a USD `Points` primitive.

        Args:
            name: Unique name for the point primitive.
            points: Point positions.
            radii: Point radii or a single shared radius.
            colors: Optional per-point colors or a shared RGB triplet.
            hidden: Whether the point primitive is hidden.

        Returns:
            Sdf.Path of the created/updated points primitive.
        """
        if points is None:
            return

        num_points = len(points)

        if radii is None:
            radii = 0.1

        if np.isscalar(radii):
            radius_interp = "constant"
        else:
            radius_interp = "vertex"

        colors, color_interp = self._normalize_point_colors(colors, num_points)

        path = self._get_path(name)
        instancer = UsdGeom.Points.Get(self.stage, path)
        if not instancer:
            self._ensure_scopes_for_path(self.stage, path)
            instancer = UsdGeom.Points.Define(self.stage, path)

            UsdGeom.Primvar(instancer.GetWidthsAttr()).SetInterpolation(radius_interp)
            UsdGeom.Primvar(instancer.GetDisplayColorAttr()).SetInterpolation(color_interp)

        instancer.GetPointsAttr().Set(points.numpy(), self._frame_index)

        # convert radii to widths for USD
        if np.isscalar(radii):
            widths = (radii * 2.0,)
        elif isinstance(radii, wp.array):
            widths = radii.numpy() * 2.0
        else:
            widths = np.array(radii) * 2.0

        instancer.GetWidthsAttr().Set(widths, self._frame_index)

        if colors is not None:
            instancer.GetDisplayColorAttr().Set(colors, self._frame_index)

        instancer.GetVisibilityAttr().Set("inherited" if not hidden else "invisible", self._frame_index)
        return instancer.GetPath()

    @override
    def log_array(self, name: str, array: wp.array[Any] | np.ndarray):
        """
        Log array data (not implemented for USD backend).

        This method is a placeholder and does not log array data in the USD backend.

        Args:
            name: Unique path/name for the array signal.
            array: Array data to visualize.
        """
        pass

    @override
    def log_scalar(self, name: str, value: int | float | bool | np.number, *, clear: bool = False, smoothing: int = 1):
        """
        Log scalar value (not implemented for USD backend).

        This method is a placeholder and does not log scalar values in the USD backend.

        Args:
            name: Unique path/name for the scalar signal.
            value: Scalar value to visualize.
            clear: Ignored by this backend.
            smoothing: Ignored by this backend.
        """
        pass

    @override
    def apply_forces(self, state: newton.State):
        """USD backend does not apply interactive forces.

        Args:
            state: Current simulation state.
        """
        pass

    def _promote_colors_to_array(self, colors, num_items):
        """
        Helper method to promote colors to a numpy array format.

        Parameters:
            colors: Input colors in various formats (wp.array, list/tuple, np.ndarray)
            num_items: Number of items that need colors

        Returns:
            np.ndarray: Colors as numpy array with shape (num_items, 3)
        """
        if colors is None:
            return None

        if isinstance(colors, wp.array):
            # Convert warp array to numpy
            return colors.numpy()
        elif isinstance(colors, list | tuple) and len(colors) == 3 and all(np.isscalar(x) for x in colors):
            # Single color (list/tuple of 3 floats) - promote to array with one value per item
            return np.tile(colors, (num_items, 1))
        elif isinstance(colors, np.ndarray):
            # Already numpy array - pass through
            return colors
        else:
            # Fallback for other formats
            return np.array(colors)

    @staticmethod
    def _is_single_rgb_triplet(colors) -> bool:
        """Returns True when colors represent one RGB triplet."""
        if isinstance(colors, np.ndarray):
            return colors.ndim == 1 and colors.shape[0] == 3

        if isinstance(colors, list | tuple):
            return len(colors) == 3 and all(np.isscalar(x) for x in colors)

        return False

    def _normalize_point_colors(self, colors, num_points):
        """Normalize point colors and return (values, interpolation token)."""
        if colors is None:
            return None, "constant"

        if isinstance(colors, wp.array):
            colors = colors.numpy()

        if self._is_single_rgb_triplet(colors):
            colors_arr = np.asarray(colors, dtype=np.float32)
            return colors_arr.reshape(1, 3), "constant"

        if isinstance(colors, np.ndarray):
            return colors, "vertex"

        if isinstance(colors, list | tuple):
            # Keep list/tuple inputs as-is for existing valid per-point color inputs.
            if len(colors) == num_points:
                return colors, "vertex"
            return np.asarray(colors), "vertex"

        return np.asarray(colors), "vertex"

    @staticmethod
    def _ensure_scopes_for_path(stage: Usd.Stage, prim_path_str: str):
        """
        Ensure that all parent prims in the hierarchy exist as 'Scope' prims.

        If a prim does not exist at the given path, this method creates all
        non-existent parent prims in its hierarchy as 'Scope' prims. This is
        useful for ensuring a valid hierarchy before defining a prim.

        Parameters:
            stage: The USD stage to operate on.
            prim_path_str: The Sdf.Path string for the target prim.
        """
        # Convert the string to an Sdf.Path object for robust manipulation
        prim_path = Sdf.Path(prim_path_str)

        # First, check if the target prim already exists.
        if stage.GetPrimAtPath(prim_path):
            return

        # We only want to create the parent hierarchy, not the final prim itself.
        parent_path = prim_path.GetParentPath()

        # GetPrefixes() provides a convenient list of all ancestor paths.
        # For "/A/B/C", it returns ["/", "/A", "/A/B"].
        for path in parent_path.GetPrefixes():
            # The absolute root path ('/') always exists, so we can skip it.
            if path == Sdf.Path.absoluteRootPath:
                continue

            # Check if a prim exists at the current ancestor path.
            if not stage.GetPrimAtPath(path):
                stage.DefinePrim(path, "Scope")
