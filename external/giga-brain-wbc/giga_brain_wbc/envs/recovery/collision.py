"""Compact full-body collision support model for synthetic fallen resets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from isaaclab.utils.math import quat_apply, quat_inv
import torch


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CollisionProxyModel:
    """Evaluate the lowest collision point from full reference body transforms."""

    def __init__(
        self,
        asset_path: str | Path,
        urdf_path: str | Path,
        body_names: Sequence[str],
        device: torch.device | str,
    ):
        asset_path = Path(asset_path)
        urdf_path = Path(urdf_path)
        with np.load(asset_path, allow_pickle=False) as payload:
            metadata = json.loads(str(payload["metadata_json"].item()))
            primitive_body_indices = payload["primitive_body_indices"].astype(np.int64)
            primitive_centers = payload["primitive_centers"].astype(np.float32)
            primitive_axes = payload["primitive_axes"].astype(np.float32)
            primitive_radii = payload["primitive_radii"].astype(np.float32)
            primitive_half_lengths = payload["primitive_half_lengths"].astype(np.float32)
            mesh_body_indices = payload["mesh_body_indices"].astype(np.int64)
            mesh_vertex_offsets = payload["mesh_vertex_offsets"].astype(np.int64)
            mesh_vertices = payload["mesh_vertices"].astype(np.float32)
            mesh_support_margins = payload.get(
                "mesh_support_margins",
                np.zeros(len(mesh_body_indices), dtype=np.float32),
            ).astype(np.float32)

        if metadata["body_names"] != list(body_names):
            raise ValueError(
                "Collision proxy body order does not match the motion-library body order"
            )
        if not metadata.get("replace_cylinders_with_capsules", False):
            raise ValueError("Recovery collision proxy must model converted capsules")
        actual_urdf_hash = file_sha256(urdf_path)
        if metadata["urdf_sha256"] != actual_urdf_hash:
            raise ValueError(
                f"Collision proxy URDF hash mismatch: {metadata['urdf_sha256']} "
                f"!= {actual_urdf_hash}"
            )

        self.asset_path = asset_path
        self.metadata = metadata
        self.primitive_body_indices = torch.as_tensor(
            primitive_body_indices, dtype=torch.long, device=device
        )
        self.primitive_centers = torch.as_tensor(
            primitive_centers, dtype=torch.float32, device=device
        )
        self.primitive_axes = torch.as_tensor(
            primitive_axes, dtype=torch.float32, device=device
        )
        self.primitive_radii = torch.as_tensor(
            primitive_radii, dtype=torch.float32, device=device
        )
        self.primitive_half_lengths = torch.as_tensor(
            primitive_half_lengths, dtype=torch.float32, device=device
        )
        self.mesh_body_indices = torch.as_tensor(
            mesh_body_indices, dtype=torch.long, device=device
        )
        self.mesh_vertex_offsets = mesh_vertex_offsets.tolist()
        self.mesh_vertices = torch.as_tensor(
            mesh_vertices, dtype=torch.float32, device=device
        )
        self.mesh_support_margins = torch.as_tensor(
            mesh_support_margins, dtype=torch.float32, device=device
        )
        self.maximum_support_margin_m = float(mesh_support_margins.max(initial=0.0))

    def minimum_relative_height(
        self,
        body_pos_relative: torch.Tensor,
        body_quat_w: torch.Tensor,
    ) -> torch.Tensor:
        """Return the lowest collision point z relative to the root."""
        if body_pos_relative.ndim != 3 or body_quat_w.ndim != 3:
            raise ValueError("Expected full body transforms with shape [N, B, ...]")
        if body_pos_relative.shape[:2] != body_quat_w.shape[:2]:
            raise ValueError("Body position/quaternion shapes do not match")
        if body_pos_relative.shape[1] != len(self.metadata["body_names"]):
            raise ValueError("Full-body transform count does not match collision proxy")

        batch_size = body_pos_relative.shape[0]
        min_height = torch.full(
            (batch_size,),
            torch.inf,
            dtype=body_pos_relative.dtype,
            device=body_pos_relative.device,
        )
        if len(self.primitive_body_indices) > 0:
            body_pos = body_pos_relative[:, self.primitive_body_indices]
            body_quat = body_quat_w[:, self.primitive_body_indices]
            center_w = body_pos + quat_apply(
                body_quat,
                self.primitive_centers.to(dtype=body_pos.dtype)
                .unsqueeze(0)
                .expand(batch_size, -1, -1),
            )
            axis_w = quat_apply(
                body_quat,
                self.primitive_axes.to(dtype=body_pos.dtype)
                .unsqueeze(0)
                .expand(batch_size, -1, -1),
            )
            primitive_min = (
                center_w[..., 2]
                - self.primitive_radii.to(dtype=body_pos.dtype).unsqueeze(0)
                - self.primitive_half_lengths.to(dtype=body_pos.dtype).unsqueeze(0)
                * axis_w[..., 2].abs()
            )
            min_height = torch.minimum(min_height, primitive_min.min(dim=1).values)

        world_z = torch.zeros(
            batch_size,
            3,
            dtype=body_pos_relative.dtype,
            device=body_pos_relative.device,
        )
        world_z[:, 2] = 1.0
        for mesh_index, body_index in enumerate(self.mesh_body_indices.tolist()):
            start = self.mesh_vertex_offsets[mesh_index]
            end = self.mesh_vertex_offsets[mesh_index + 1]
            vertices = self.mesh_vertices[start:end].to(dtype=body_pos_relative.dtype)
            world_z_in_body = quat_apply(quat_inv(body_quat_w[:, body_index]), world_z)
            local_support = (
                torch.matmul(world_z_in_body, vertices.T).min(dim=1).values
                - self.mesh_support_margins[mesh_index].to(
                    dtype=body_pos_relative.dtype
                )
            )
            mesh_min = body_pos_relative[:, body_index, 2] + local_support
            min_height = torch.minimum(min_height, mesh_min)

        if not torch.isfinite(min_height).all():
            raise RuntimeError("Collision proxy produced a non-finite minimum height")
        return min_height
