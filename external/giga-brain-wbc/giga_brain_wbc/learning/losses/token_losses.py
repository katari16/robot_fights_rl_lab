"""Loss functions for token-based models."""

import math

from loguru import logger
import torch
from torch import nn
import torch.nn.functional as F



# =============================================================================
# Helper Functions
# =============================================================================


def _build_frame_mask_for_loss(frame_mask, num_frames_in_tensor):
    """Build a frame mask for a loss tensor.

    Args:
        frame_mask: [..., max_frames] bool (from loss_inputs), or None
        num_frames_in_tensor: actual frame count in the loss tensor (may be < max_frames)

    Returns:
        float mask [..., num_frames], or None.  _compute_masked_loss broadcasts it to the target shape.
    """
    if frame_mask is None:
        return None
    return frame_mask[..., :num_frames_in_tensor].float()


def _elementwise_loss(pred, gt, loss_type="mse"):
    """Per-element loss with ``reduction='none'`` (same definition as ``_compute_masked_loss``)."""
    if loss_type == "mse":
        return F.mse_loss(pred, gt, reduction="none")
    if loss_type == "l1":
        return F.l1_loss(pred, gt, reduction="none")
    if loss_type == "huber":
        return F.huber_loss(pred, gt, reduction="none")
    raise ValueError(f"Unknown loss_type: {loss_type}")


def _compute_masked_loss(pred, gt, mask, loss_type="mse"):
    """Compute loss with optional mask, supporting all loss types.

    Uses torch loss functions with reduction='none' so masking works uniformly.
    mask is auto-broadcast to match the element-wise loss shape.
    """
    elem = _elementwise_loss(pred, gt, loss_type)
    if mask is None:
        return elem.mean()
    # Auto-expand mask [..., F] to match elem [..., F, ...]
    while mask.dim() < elem.dim():
        mask = mask.unsqueeze(-1)
    masked = elem * mask
    num_valid = mask.expand_as(elem).sum().clamp(min=1)
    return masked.sum() / num_valid


def _compute_weighted_masked_loss(pred, gt, mask, weights, loss_type="mse"):
    """Weighted masked mean of the element-wise loss.

    ``weights`` is a per-feature vector broadcast over the feature dimension.
    The normaliser is ``sum(mask * weights)``, so the result is a weighted
    average: unit weights reproduce the value of ``_compute_masked_loss`` up to
    floating-point association order, and scaling every weight by a constant
    leaves the loss unchanged.
    """
    elem = _elementwise_loss(pred, gt, loss_type)
    if elem.shape[-1] != weights.numel():
        raise ValueError(
            f"weight vector has {weights.numel()} entries but the prediction has "
            f"{elem.shape[-1]} features"
        )
    weight = weights.to(device=elem.device, dtype=elem.dtype)
    if mask is not None:
        while mask.dim() < elem.dim():
            mask = mask.unsqueeze(-1)
        mask = mask.to(device=elem.device, dtype=elem.dtype)
        numerator = (elem * weight * mask).sum()
        denominator = (weight * mask.expand_as(elem)).sum().clamp(min=1)
    else:
        numerator = (elem * weight).sum()
        denominator = weight.sum().clamp(min=1) * math.prod(elem.shape[:-1])
    return numerator / denominator


def resolve_share_balanced_weights(
    groups,
    target_shares,
    reference_shares,
    weight_clamp=None,
):
    """Turn semantic target loss shares into per-block loss weights.

    The unweighted element-wise MSE of a block ``b`` (with ``n_b`` elements and
    per-element mean square ``m_b``) contributes ``s_b ∝ n_b * m_b`` to the loss.
    To make block ``b`` contribute a target fraction ``t_b`` instead, the block
    weight must be ``w_b = t_b / s_b`` (clamped); the weighted mean normaliser
    ``sum(mask * weight)`` then turns the requested shares into the realised
    shares.

    Args:
        groups: Blocks present in this loss, in concatenation order.
        target_shares: Mapping ``group -> target share`` (absolute values are
            normalised over ``groups``; the result always sums to 1).
        reference_shares: Mapping ``group -> measured unweighted share`` of the
            same blocks (offline measurement, see ``specs/spred_root_pose.md``).
        weight_clamp: Optional ``(min, max)`` clamp applied to ``w_b`` before the
            final renormalisation. Clamping keeps pathological targets from
            dominating the gradient (and reports the realised shares).

    Returns:
        ``(weights, realised_shares)``. ``weights`` are renormalised so that
        ``sum(w_b * s_b) == 1`` (the realised shares sum to 1); a global scale
        does not change the weighted-mean loss, only the reported numbers.
    """
    groups = list(groups)
    if not groups:
        raise ValueError("share-balanced weighting needs at least one block")
    reference = {}
    for group in groups:
        if group not in reference_shares:
            raise ValueError(
                f"reference_shares is missing the measured share of block "
                f"'{group}'; measured shares are required for the share-balanced "
                f"weighting (have {sorted(reference_shares)})"
            )
        value = float(reference_shares[group])
        if value < 0.0:
            raise ValueError(f"reference_shares['{group}'] must be non-negative")
        reference[group] = value
    if sum(reference.values()) <= 0.0:
        raise ValueError("reference_shares must not be all zero")

    targets = {}
    for group in groups:
        if group not in target_shares:
            raise ValueError(
                f"target_shares is missing block '{group}'; a share-balanced "
                f"configuration must name every block of the loss "
                f"(have {sorted(target_shares)})"
            )
        value = float(target_shares[group])
        if value < 0.0:
            raise ValueError(f"target_shares['{group}'] must be non-negative")
        targets[group] = value
    total_target = sum(targets.values())
    if total_target <= 0.0:
        raise ValueError("target_shares must not be all zero")
    targets = {group: value / total_target for group, value in targets.items()}

    raw_weights = {
        group: targets[group] / reference[group] if reference[group] > 0.0 else 0.0
        for group in groups
    }
    if weight_clamp is not None:
        if len(weight_clamp) != 2:
            raise ValueError("weight_clamp must be a (min, max) pair")
        low, high = float(weight_clamp[0]), float(weight_clamp[1])
        if not (0.0 <= low <= high):
            raise ValueError("weight_clamp must satisfy 0 <= min <= max")
        raw_weights = {
            group: min(max(value, low), high) for group, value in raw_weights.items()
        }
    scale = sum(raw_weights[group] * reference[group] for group in groups)
    if scale <= 0.0:
        raise ValueError(
            "The share-balanced weights are all zero (target_shares/clamp are invalid)"
        )
    weights = {group: raw_weights[group] / scale for group in groups}
    realised = {
        group: weights[group] * reference[group] for group in groups
    }
    return weights, realised


# =============================================================================
# Robot root-pose delta target (s_pred extension)
# =============================================================================
#
# The extended ``s_pred`` head appends the robot root pose at ``t+1`` expressed
# in the robot frame at ``t``::
#
#     T_delta = T_robot(t)^-1 @ T_robot(t+1)
#     target  = [ p_delta(3) | rot6(dR)(6) ]
#     p_delta = R(q_t)^T (p_{t+1} - p_t)
#     rot6    = matrix_from_quat(R(q_t)^T R(q_{t+1}))[..., :2].reshape(-1)
#
# ``rot6`` uses the same convention as the tokenizer root-rotation block: the
# first two COLUMNS of the 3x3 matrix flattened row-major, i.e. the six numbers
# are ``[m00, m01, m10, m11, m20, m21]``.  Quaternions are scalar-first
# (``wxyz``), matching ``robot.data.root_quat_w`` and the tokenizer.

SPRED_ROOT_POSITION_DIM = 3
SPRED_ROOT_ROTATION_DIM = 6
SPRED_ROOT_POSE_DIM = SPRED_ROOT_POSITION_DIM + SPRED_ROOT_ROTATION_DIM


def quat_wxyz_to_matrix(quat: torch.Tensor) -> torch.Tensor:
    """Convert ``(..., 4)`` scalar-first quaternions to ``(..., 3, 3)`` matrices."""
    if quat.shape[-1] != 4:
        raise ValueError(f"Expected a (..., 4) quaternion, got {tuple(quat.shape)}")
    quat = quat / quat.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    w, x, y, z = quat.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1)
    row1 = torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1)
    row2 = torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def matrix_to_quat_wxyz(matrix: torch.Tensor) -> torch.Tensor:
    """Convert ``(..., 3, 3)`` rotation matrices to ``(..., 4)`` wxyz quaternions."""
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"Expected a (..., 3, 3) matrix, got {tuple(matrix.shape)}")
    m = matrix
    # Branch-free enough for the loss/test path: use the largest diagonal term.
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    eps = torch.finfo(m.dtype).eps

    def _case0():
        s = torch.sqrt((trace + 1.0).clamp(min=eps)) * 2.0
        return torch.stack(
            [
                0.25 * s,
                (m[..., 2, 1] - m[..., 1, 2]) / s,
                (m[..., 0, 2] - m[..., 2, 0]) / s,
                (m[..., 1, 0] - m[..., 0, 1]) / s,
            ],
            dim=-1,
        )

    def _case1():
        s = torch.sqrt((1.0 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2]).clamp(min=eps)) * 2.0
        return torch.stack(
            [
                (m[..., 2, 1] - m[..., 1, 2]) / s,
                0.25 * s,
                (m[..., 0, 1] + m[..., 1, 0]) / s,
                (m[..., 0, 2] + m[..., 2, 0]) / s,
            ],
            dim=-1,
        )

    def _case2():
        s = torch.sqrt((1.0 + m[..., 1, 1] - m[..., 0, 0] - m[..., 2, 2]).clamp(min=eps)) * 2.0
        return torch.stack(
            [
                (m[..., 0, 2] - m[..., 2, 0]) / s,
                (m[..., 0, 1] + m[..., 1, 0]) / s,
                0.25 * s,
                (m[..., 1, 2] + m[..., 2, 1]) / s,
            ],
            dim=-1,
        )

    def _case3():
        s = torch.sqrt((1.0 + m[..., 2, 2] - m[..., 0, 0] - m[..., 1, 1]).clamp(min=eps)) * 2.0
        return torch.stack(
            [
                (m[..., 1, 0] - m[..., 0, 1]) / s,
                (m[..., 0, 2] + m[..., 2, 0]) / s,
                (m[..., 1, 2] + m[..., 2, 1]) / s,
                0.25 * s,
            ],
            dim=-1,
        )

    case0 = _case0()
    case1 = _case1()
    case2 = _case2()
    case3 = _case3()
    cond1 = (m[..., 0, 0] > m[..., 1, 1]) & (m[..., 0, 0] > m[..., 2, 2])
    cond2 = m[..., 1, 1] > m[..., 2, 2]
    quat = torch.where(
        (trace > 0.0).unsqueeze(-1),
        case0,
        torch.where(
            cond1.unsqueeze(-1),
            case1,
            torch.where(cond2.unsqueeze(-1), case2, case3),
        ),
    )
    return quat / quat.norm(dim=-1, keepdim=True).clamp(min=eps)


def matrix_to_rot6(matrix: torch.Tensor) -> torch.Tensor:
    """First two columns of ``(..., 3, 3)`` matrices, flattened row-major."""
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"Expected a (..., 3, 3) matrix, got {tuple(matrix.shape)}")
    return matrix[..., :2].reshape(*matrix.shape[:-2], SPRED_ROOT_ROTATION_DIM)


def rot6_to_matrix(six: torch.Tensor) -> torch.Tensor:
    """Orthonormalise a 6D rotation block back to ``(..., 3, 3)``.

    Inverse of :func:`matrix_to_rot6` for valid rotations: the first two
    columns are re-orthonormalised (Gram-Schmidt) and the third is their cross
    product. This keeps the composition well-defined even for predicted
    (non-orthonormal) blocks.
    """
    if six.shape[-1] != SPRED_ROOT_ROTATION_DIM:
        raise ValueError(f"Expected a (..., 6) rotation block, got {tuple(six.shape)}")
    c0 = six[..., [0, 2, 4]]
    c1 = six[..., [1, 3, 5]]
    c0 = c0 / c0.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    c1 = c1 - (c0 * c1).sum(dim=-1, keepdim=True) * c0
    c1 = c1 / c1.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    c2 = torch.cross(c0, c1, dim=-1)
    return torch.stack([c0, c1, c2], dim=-1)


def root_pose_delta(pose_t: torch.Tensor, pose_t1: torch.Tensor) -> torch.Tensor:
    """``T_robot(t)^-1 @ T_robot(t+1)`` as ``[p_delta(3) | rot6(6)]``.

    Args:
        pose_t: ``(..., 7)`` world pose ``[pos(3) | quat wxyz(4)]`` at frame ``t``.
        pose_t1: ``(..., 7)`` world pose at frame ``t+1``.

    Returns:
        ``(..., 9)`` target: translation expressed in the robot frame at ``t``
        followed by the 6D rotation block of ``R(q_t)^T R(q_{t+1})``.
    """
    if pose_t.shape[-1] != 7 or pose_t1.shape[-1] != 7:
        raise ValueError(
            "root_pose_delta expects (..., 7) pose tensors, got "
            f"{tuple(pose_t.shape)} and {tuple(pose_t1.shape)}"
        )
    pos_t, quat_t = pose_t[..., :3], pose_t[..., 3:]
    pos_t1, quat_t1 = pose_t1[..., :3], pose_t1[..., 3:]
    rot_t = quat_wxyz_to_matrix(quat_t)
    rot_t1 = quat_wxyz_to_matrix(quat_t1)
    delta_pos = torch.einsum("...ji,...j->...i", rot_t, pos_t1 - pos_t)
    delta_rot = torch.einsum("...ji,...jk->...ik", rot_t, rot_t1)
    return torch.cat([delta_pos, matrix_to_rot6(delta_rot)], dim=-1)


def apply_root_pose_delta(pose_t: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Re-apply a ``[p_delta(3) | rot6(6)]`` delta to ``pose_t``.

    Inverse of :func:`root_pose_delta`; used by tests and by the evaluation
    side to turn a predicted ``s_pred`` root-delta into a world pose.
    """
    if delta.shape[-1] != SPRED_ROOT_POSE_DIM:
        raise ValueError(f"Expected a (..., 9) root delta, got {tuple(delta.shape)}")
    pos_t, quat_t = pose_t[..., :3], pose_t[..., 3:]
    rot_t = quat_wxyz_to_matrix(quat_t)
    pos = pos_t + torch.einsum("...ij,...j->...i", rot_t, delta[..., :SPRED_ROOT_POSITION_DIM])
    rot = torch.matmul(rot_t, rot6_to_matrix(delta[..., SPRED_ROOT_POSITION_DIM:]))
    return torch.cat([pos, matrix_to_quat_wxyz(rot)], dim=-1)


class G1AnchorReconLoss(nn.Module):
    """Loss that compares g1_kin decoder output with g1_anchor tokenizer observations.

    The g1_kin decoder is now expected to output g1_anchor-format data
    (command_multi_future + root_rot_dif + root_pos_dif at 50Hz).
    ``target_key`` optionally selects a clean flattened reconstruction target
    while preserving semantic per-block outputs for cycle re-encoding.

    Two weighting modes are supported (both default to the historical unweighted
    MSE when unset):

    * ``block_weights``: explicit per-block weights (default 1.0);
    * ``target_shares`` + ``reference_shares``: share-balanced weighting. Each
      block gets ``w_b = target_share_b / measured_share_b`` (clamped, then
      renormalised), so the loss contribution of every semantic block follows the
      requested target share instead of being dominated by the joint block. See
      :func:`resolve_share_balanced_weights`.
    """

    RECON_VALID_REDUCTIONS = ("mean", "weighted_mean", "block_mean")

    def __init__(
        self,
        loss_type="mse",
        target_key=None,
        block_weights=None,
        target_shares=None,
        reference_shares=None,
        weight_clamp=None,
        reduction=None,
        **kwargs,  # noqa: ARG002
    ):
        super().__init__()
        self.loss_type = loss_type
        self.target_key = target_key
        # ``reduction`` selects how the per-block terms are combined:
        #   "mean"          historical plain mean over every element (default when
        #                   no weights are configured) -- bit-identical to before;
        #   "weighted_mean" single weighted mean, normaliser sum(mask * weight);
        #   "block_mean"    sum_b lambda_b * MSE_b / sum_b lambda_b (default when
        #                   weights are configured), which keeps every block's
        #                   gradient independent of the other blocks' lambdas.
        # ``last_group_mse`` keeps the detached per-block errors of the latest
        # forward pass so a trainer can log them.
        self.reduction = reduction
        if reduction is not None and reduction not in self.RECON_VALID_REDUCTIONS:
            raise ValueError(
                f"Unknown reduction {reduction!r}; expected one of "
                f"{self.RECON_VALID_REDUCTIONS}"
            )
        self.last_group_mse = None
        # Optional per-output-block weights, keyed by the decoder output feature
        # name (the same names as ``decoders_cfg["g1_kin"]["outputs"]``).
        # Missing blocks default to 1.0, so an empty dict reproduces the
        # unweighted loss exactly.  Weights are applied per flattened element
        # (every frame of every block) and normalised by ``sum(mask * weight)``,
        # which keeps the total loss magnitude comparable to the unweighted one.
        self.block_weights = {
            str(key): float(value) for key, value in (block_weights or {}).items()
        }
        if any(value < 0.0 for value in self.block_weights.values()):
            raise ValueError("block_weights must be non-negative")
        # Share-balanced mode: derive the block weights from the measured
        # unweighted MSE share of each block and the requested target share.
        self.target_shares = {
            str(key): float(value) for key, value in (target_shares or {}).items()
        }
        self.reference_shares = {
            str(key): float(value) for key, value in (reference_shares or {}).items()
        }
        self.weight_clamp = tuple(weight_clamp) if weight_clamp is not None else None
        self.resolved_block_weights = None
        self.resolved_block_shares = None

    def _effective_reduction(self):
        """Resolved reduction mode (explicit config wins)."""
        if self.reduction is not None:
            return self.reduction
        if self.block_weights or self.target_shares:
            return "weighted_mean"
        return "mean"

    def _resolve_block_weights(self, output_keys):
        """Resolve the per-block weights once the decoder outputs are known."""
        if self.resolved_block_weights is not None:
            return self.resolved_block_weights
        if self.target_shares:
            weights, realised = resolve_share_balanced_weights(
                output_keys,
                self.target_shares,
                self.reference_shares,
                self.weight_clamp,
            )
            unknown = set(self.block_weights) - set(output_keys)
            if unknown:
                raise ValueError(
                    f"Unknown block_weights entries {sorted(unknown)}; expected a "
                    f"subset of the g1_kin outputs {list(output_keys)}"
                )
            # Explicit per-block weights override the derived value.
            for key, value in self.block_weights.items():
                weights[key] = value
            self.resolved_block_shares = {
                key: weights[key] * self.reference_shares.get(key, 0.0)
                for key in output_keys
            }
        else:
            unknown = set(self.block_weights) - set(output_keys)
            if unknown:
                raise ValueError(
                    f"Unknown block_weights entries {sorted(unknown)}; expected a "
                    f"subset of the g1_kin outputs {list(output_keys)}"
                )
            weights = {
                key: self.block_weights.get(key, 1.0) for key in output_keys
            }
            self.resolved_block_shares = None
        self.resolved_block_weights = weights
        return weights

    def _block_weight_vector(self, decoded_outputs, output_keys):
        """Per-feature weight vector matching the concatenated ``g1_kin`` output."""
        weights = self._resolve_block_weights(output_keys)
        dims = [decoded_outputs["g1_kin"][key].shape[-1] for key in output_keys]
        return torch.cat(
            [
                torch.full(
                    (dim,),
                    weights.get(key, 1.0),
                    dtype=decoded_outputs["g1_kin"][key].dtype,
                    device=decoded_outputs["g1_kin"][key].device,
                )
                for key, dim in zip(output_keys, dims)
            ]
        )

    def forward(self, loss_inputs):
        tokenizer_obs = loss_inputs["tokenizer_obs"]
        decoders_cfg = loss_inputs["decoders_cfg"]
        decoded_outputs = loss_inputs["decoded_outputs"]
        frame_mask = loss_inputs.get("frame_mask", None)

        output_keys = list(decoders_cfg["g1_kin"]["outputs"])
        g1_anchor_pred = torch.cat(
            [decoded_outputs["g1_kin"][key] for key in output_keys], dim=-1
        )
        if self.target_key is None:
            g1_anchor_target = torch.cat(
                [tokenizer_obs[key] for key in output_keys], dim=-1
            )
        else:
            g1_anchor_target = tokenizer_obs[self.target_key]
            if g1_anchor_target.ndim + 1 == g1_anchor_pred.ndim:
                expected_flat_dim = (
                    g1_anchor_pred.shape[-2] * g1_anchor_pred.shape[-1]
                )
                if g1_anchor_target.shape[-1] != expected_flat_dim:
                    raise ValueError(
                        f"Clean reconstruction target '{self.target_key}' has "
                        f"dimension {g1_anchor_target.shape[-1]}, expected {expected_flat_dim}"
                    )
                num_frames = g1_anchor_pred.shape[-2]
                feature_dims = [
                    decoded_outputs["g1_kin"][key].shape[-1] for key in output_keys
                ]
                # Clean targets flatten each feature block independently.
                target_blocks = g1_anchor_target.split(
                    [num_frames * dim for dim in feature_dims], dim=-1
                )
                g1_anchor_target = torch.cat(
                    [
                        block.reshape(*block.shape[:-1], num_frames, dim)
                        for block, dim in zip(target_blocks, feature_dims)
                    ],
                    dim=-1,
                )
        loss_start_index = loss_inputs.get("loss_start_index", 0)
        if loss_start_index:
            g1_anchor_target = g1_anchor_target[:, loss_start_index:]
            g1_anchor_pred = g1_anchor_pred[:, loss_start_index:]
            if frame_mask is not None:
                frame_mask = frame_mask[:, loss_start_index:]

        if g1_anchor_pred.shape[-2] < g1_anchor_target.shape[-2]:
            g1_anchor_target = g1_anchor_target[..., : g1_anchor_pred.shape[-2], :]
        elif g1_anchor_pred.shape[-2] > g1_anchor_target.shape[-2]:
            g1_anchor_pred = g1_anchor_pred[..., : g1_anchor_target.shape[-2], :]

        num_frames = g1_anchor_target.shape[-2]
        mask = _build_frame_mask_for_loss(frame_mask, num_frames)

        reduction = self._effective_reduction()
        if reduction == "mean":
            # Default path: keep the historical unweighted reduction bit-identical.
            return _compute_masked_loss(g1_anchor_pred, g1_anchor_target, mask, self.loss_type)
        if reduction == "weighted_mean":
            weights = self._block_weight_vector(decoded_outputs, output_keys)
            return _compute_weighted_masked_loss(
                g1_anchor_pred, g1_anchor_target, mask, weights, self.loss_type
            )
        # block_mean: every semantic block contributes its own mean error, so a
        # large lambda cannot shrink the other blocks' gradients.
        lambdas = self._resolve_block_weights(output_keys)
        dims = [decoded_outputs["g1_kin"][key].shape[-1] for key in output_keys]
        pred_blocks = g1_anchor_pred.split(dims, dim=-1)
        target_blocks = g1_anchor_target.split(dims, dim=-1)
        total = g1_anchor_pred.new_zeros(())
        lambda_sum = g1_anchor_pred.new_zeros(())
        metrics = {}
        for key, pred_block, target_block in zip(output_keys, pred_blocks, target_blocks):
            lam = float(lambdas.get(key, 1.0))
            if lam == 0.0:
                continue
            block_loss = _compute_masked_loss(
                pred_block, target_block, mask, self.loss_type
            )
            total = total + lam * block_loss
            lambda_sum = lambda_sum + lam
            metrics[key] = float(block_loss.detach())
        self.last_group_mse = metrics
        return total / lambda_sum.clamp(min=1e-9)


def _next_frame_prediction_mask(loss_inputs, sequence_length, device):
    """Return valid ``t -> t+1`` pairs after burn-in and episode boundaries."""
    if sequence_length < 2:
        return torch.zeros(
            loss_inputs["batch_size"], 0, dtype=torch.bool, device=device
        )
    valid = torch.ones(
        loss_inputs["batch_size"],
        sequence_length - 1,
        dtype=torch.bool,
        device=device,
    )
    loss_start_index = max(int(loss_inputs.get("loss_start_index", 0)), 0)
    if loss_start_index:
        valid[:, : min(loss_start_index, valid.shape[1])] = False

    episode_attnmask = loss_inputs.get("episode_attnmask")
    if episode_attnmask is not None:
        if episode_attnmask.shape[-2:] != (sequence_length, sequence_length):
            raise ValueError(
                "episode_attnmask shape does not match prediction sequence: "
                f"{tuple(episode_attnmask.shape)} vs sequence_length={sequence_length}"
            )
        # Pair i is invalid when frame i+1 belongs to a different episode
        # than frame i. True means blocked in the attention-mask convention.
        crossed_episode = episode_attnmask[:, 1:, :-1].diagonal(dim1=-2, dim2=-1)
        valid &= ~crossed_episode.to(device=device, dtype=torch.bool)
    return valid


class ZGmmNllLoss(nn.Module):
    """Conditional diagonal-GMM NLL for the next raw continuous latent."""

    def __init__(
        self,
        decoder_name="g1_dyn",
        prediction_key="z_gmm",
        num_components=4,
        z_dim=64,
        min_log_sigma=-3.0,
        max_log_sigma=10.0,
        **kwargs,  # noqa: ARG002
    ):
        super().__init__()
        self.decoder_name = decoder_name
        self.prediction_key = prediction_key
        self.num_components = int(num_components)
        self.z_dim = int(z_dim)
        self.min_log_sigma = float(min_log_sigma)
        self.max_log_sigma = float(max_log_sigma)
        if self.num_components <= 0 or self.z_dim <= 0:
            raise ValueError("num_components and z_dim must be positive")

    @property
    def parameter_dim(self):
        return self.num_components * (1 + 2 * self.z_dim)

    def forward(self, loss_inputs):
        params = loss_inputs["decoded_outputs"][self.decoder_name][self.prediction_key]
        raw_tokens = loss_inputs["all_tokens_raw"]
        targets = raw_tokens.reshape(*raw_tokens.shape[:-2], -1)
        if params.shape[-1] != self.parameter_dim:
            raise ValueError(
                f"{self.prediction_key} has {params.shape[-1]} features; "
                f"expected {self.parameter_dim}"
            )
        if targets.shape[-1] != self.z_dim:
            raise ValueError(
                f"Raw latent has {targets.shape[-1]} features; expected {self.z_dim}"
            )
        sequence_length = params.shape[1]
        if sequence_length < 2:
            return params.sum() * 0.0

        pred = params[:, :-1]
        target_next = targets[:, 1:].unsqueeze(-2)
        logits = pred[..., : self.num_components]
        mean_start = self.num_components
        scale_start = mean_start + self.num_components * self.z_dim
        means = pred[..., mean_start:scale_start].reshape(
            *pred.shape[:-1], self.num_components, self.z_dim
        )
        log_sigma = pred[..., scale_start:].reshape(
            *pred.shape[:-1], self.num_components, self.z_dim
        )
        log_sigma = log_sigma.clamp(self.min_log_sigma, self.max_log_sigma)

        normalized_sq = ((target_next - means) * torch.exp(-log_sigma)).square()
        component_log_prob = -0.5 * (
            normalized_sq + 2.0 * log_sigma + math.log(2.0 * math.pi)
        ).mean(dim=-1)
        mixture_log_prob = torch.logsumexp(
            F.log_softmax(logits, dim=-1) + component_log_prob,
            dim=-1,
        )
        valid = _next_frame_prediction_mask(
            loss_inputs, sequence_length, mixture_log_prob.device
        )
        if not valid.any():
            return params.sum() * 0.0
        return -mixture_log_prob[valid].mean()


class SPredLoss(nn.Module):
    """MSE for the next proprioceptive state, excluding the previous action.

    The target is built from ``loss_inputs["s_obs_indices"]`` when the backbone
    can resolve the policy observation layout. Those indices keep every state
    term (including ``gravity_dir``) and drop only the previous action, so the
    target stays correct whether optional terms such as ``body_lin_acc`` are
    enabled or not.

    When the environment enables the root-pose extension (``s_pred_root_pose``)
    the head also predicts the robot root pose at ``t+1`` relative to ``t``
    (``[p_delta(3) | rot6(6)]``). The target is built from
    ``loss_inputs["s_obs_root_pose"]`` (world pose ``[pos(3) | quat wxyz(4)]``
    per frame) and shares the same next-frame validity mask as the state target,
    so burn-in frames and pair crossings at episode boundaries are excluded for
    both parts.

    ``target_dim`` is a legacy fallback that takes the first ``target_dim``
    entries of the proprioception vector and takes precedence over the resolved
    indices. Use it only to keep the target contract of a checkpoint trained
    before the layout-driven target existed.

    ``term_weights`` re-weights the state target per observation term (by term
    name), and ``root_pose_weights`` re-weights the appended root-pose delta.
    Both default to 1.0, which keeps the historical unweighted loss.

    Alternatively ``target_shares`` + ``reference_shares`` derive the weights
    from the measured unweighted share of every semantic block (see
    :func:`resolve_share_balanced_weights`); explicit ``term_weights`` /
    ``root_pose_weights`` entries then override individual derived weights.
    Block keys of ``target_shares`` are the policy term names plus
    ``root_pos_delta`` / ``root_rot_delta`` for the appended root pose.
    """

    #: Group names of the appended root-pose delta inside ``target_shares``.
    ROOT_POSITION_GROUP = "root_pos_delta"
    ROOT_ROTATION_GROUP = "root_rot_delta"

    def __init__(
        self,
        decoder_name="g1_dyn",
        prediction_key="s_pred",
        target_dim=None,
        term_weights=None,
        root_pose_weights=None,
        target_shares=None,
        reference_shares=None,
        weight_clamp=None,
        reduction=None,
        **kwargs,  # noqa: ARG002
    ):
        super().__init__()
        self.decoder_name = decoder_name
        self.prediction_key = prediction_key
        # See ``G1AnchorReconLoss``: "mean" (historical), "weighted_mean" (single
        # weighted mean) or "block_mean" (sum_b lambda_b * MSE_b / sum_b lambda_b).
        self.reduction = reduction
        if reduction is not None and reduction not in (
            "mean",
            "weighted_mean",
            "block_mean",
        ):
            raise ValueError(
                f"Unknown reduction {reduction!r}; expected one of "
                "('mean', 'weighted_mean', 'block_mean')"
            )
        self.last_group_mse = None
        self.target_dim = int(target_dim) if target_dim is not None else None
        self._warned_legacy_target = False
        self._warned_noisy_target = False
        if self.target_dim is not None and self.target_dim <= 0:
            raise ValueError("target_dim must be positive")
        self.term_weights = {
            str(key): float(value) for key, value in (term_weights or {}).items()
        }
        if any(value < 0.0 for value in self.term_weights.values()):
            raise ValueError("term_weights must be non-negative")
        self.root_pose_weights = None
        if root_pose_weights is not None:
            root_pose_weights = dict(root_pose_weights)
            unknown = set(root_pose_weights) - {"position", "rotation"}
            if unknown:
                raise ValueError(
                    f"Unknown root_pose_weights entries {sorted(unknown)}; expected "
                    "'position' and/or 'rotation'"
                )
            self.root_pose_weights = {
                self.ROOT_POSITION_GROUP: float(root_pose_weights.get("position", 1.0)),
                self.ROOT_ROTATION_GROUP: float(root_pose_weights.get("rotation", 1.0)),
            }
            if any(value < 0.0 for value in self.root_pose_weights.values()):
                raise ValueError("root_pose_weights must be non-negative")
        self.target_shares = {
            str(key): float(value) for key, value in (target_shares or {}).items()
        }
        self.reference_shares = {
            str(key): float(value) for key, value in (reference_shares or {}).items()
        }
        self.weight_clamp = tuple(weight_clamp) if weight_clamp is not None else None
        # Resolved lazily on the first forward pass: the policy term names (and
        # therefore the block list) are only known from the observation layout.
        self.resolved_group_weights = None
        self.resolved_group_shares = None
        self._resolved_group_key = None

    def _resolve_target_indices(self, state, loss_inputs, clean=False):
        """Return ``(indices, target_dim)`` used to slice the next state.

        An explicit ``target_dim`` wins over ``loss_inputs["s_obs_indices"]`` and
        restores the legacy "first N dims" contract, which is what resuming a
        checkpoint trained before the layout-driven target requires (the head
        width and the target slice must stay in sync).

        ``clean=True`` means ``state`` is the already-compressed, noise-free
        target assembled by the backbone: no gather indices are needed.
        """
        if clean:
            target_dim = int(state.shape[-1])
            if target_dim <= 0:
                raise ValueError("The next-state target must select at least one feature")
            return None, target_dim
        indices = loss_inputs.get("s_obs_indices", None)
        if self.target_dim is not None:
            target_dim = self.target_dim
            indices = list(range(target_dim))
            if (
                loss_inputs.get("s_obs_indices", None) is not None
                and len(loss_inputs["s_obs_indices"]) != target_dim
                and not self._warned_legacy_target
            ):
                self._warned_legacy_target = True
                logger.warning(
                    "{}: target_dim={} overrides the layout-resolved target ({} features); "
                    "using the legacy first-N slice.",
                    self.prediction_key,
                    target_dim,
                    len(loss_inputs["s_obs_indices"]),
                )
        elif indices is not None:
            indices = [int(index) for index in indices]
            target_dim = len(indices)
        else:
            raise ValueError(
                "Cannot build the next-state target: loss_inputs['s_obs_indices'] is "
                "unavailable and target_dim is unset"
            )
        if target_dim <= 0:
            raise ValueError("The next-state target must select at least one feature")
        if state.shape[-1] <= indices[-1]:
            raise ValueError(
                f"Proprioception has {state.shape[-1]} features; cannot select index "
                f"{indices[-1]} for the next-state target"
            )
        return indices, target_dim

    def _state_terms(self, loss_inputs):
        """Policy term names that make up the next-state target, in order."""
        term_ranges = loss_inputs.get("s_obs_term_ranges", None)
        if not term_ranges:
            return None
        return [str(entry[0]) for entry in term_ranges]

    def _resolve_group_weights(self, state_terms, root_enabled):
        """Weights of every semantic block of the loss (cached per block list).

        Uses ``target_shares``/``reference_shares`` when configured, otherwise
        falls back to the explicit per-term weights (all 1.0 by default, which
        keeps the historical unweighted loss). Returns a dict keyed by the policy
        term names plus ``root_pos_delta`` / ``root_rot_delta``.
        """
        root_groups = (
            [self.ROOT_POSITION_GROUP, self.ROOT_ROTATION_GROUP] if root_enabled else []
        )
        # ``state_terms`` is None when the backbone could not resolve the policy
        # observation layout. In that case the next-state target is the legacy
        # first-N slice, per-term weights cannot be mapped and are ignored (with a
        # warning) instead of raising on "unknown blocks".
        term_weights = self.term_weights
        target_shares = self.target_shares
        if state_terms is None:
            if term_weights or target_shares:
                logger.warning(
                    "SPredLoss: per-term weights need the policy observation layout, "
                    "which is unavailable for this run; using 1.0 for the state block."
                )
            term_weights = {}
            target_shares = {}
        groups = list(state_terms or []) + root_groups
        cache_key = tuple(groups)
        if self._resolved_group_key == cache_key:
            return self.resolved_group_weights

        if target_shares:
            if not root_enabled:
                # A legacy 64-d head has no root-pose block: drop those targets and
                # let the remaining shares renormalise.
                targets = {
                    key: value
                    for key, value in target_shares.items()
                    if key not in (self.ROOT_POSITION_GROUP, self.ROOT_ROTATION_GROUP)
                }
            else:
                targets = dict(target_shares)
            weights, realised = resolve_share_balanced_weights(
                groups, targets, self.reference_shares, self.weight_clamp
            )
            unknown = (set(term_weights) | set(self.root_pose_weights or {})) - set(groups)
            if unknown:
                raise ValueError(
                    f"SPredLoss explicit weights reference unknown blocks {sorted(unknown)}; "
                    f"the loss contains {groups}"
                )
            for key, value in term_weights.items():
                weights[key] = value
            for key, value in (self.root_pose_weights or {}).items():
                weights[key] = value
            self.resolved_group_shares = {
                key: (weights[key] * self.reference_shares.get(key, 0.0))
                for key in groups
            }
        else:
            requested = set(term_weights) | set(self.root_pose_weights or {})
            if not root_enabled:
                # A 64-d (legacy) head simply has no root-pose block; the
                # configured root weights are inapplicable rather than wrong.
                requested -= {self.ROOT_POSITION_GROUP, self.ROOT_ROTATION_GROUP}
            unknown = requested - set(groups)
            if unknown:
                raise ValueError(
                    f"SPredLoss explicit weights reference unknown blocks {sorted(unknown)}; "
                    f"the loss contains {groups}"
                )
            weights = {name: term_weights.get(name, 1.0) for name in state_terms or []}
            for key in root_groups:
                weights[key] = (self.root_pose_weights or {}).get(key, 1.0)
            # ``root_groups`` is empty for a legacy 64-d head, so nothing leaks.
            self.resolved_group_shares = None
        self.resolved_group_weights = weights
        self._resolved_group_key = cache_key
        return weights

    def _state_weight_vector(self, target_dim, reference, loss_inputs, group_weights):
        """Per-feature weights of the next-state target."""
        weights = torch.ones(target_dim, device=reference.device, dtype=reference.dtype)
        term_ranges = loss_inputs.get("s_obs_term_ranges", None)
        if not term_ranges:
            raise ValueError(
                "Per-term loss weights need loss_inputs['s_obs_term_ranges']; the "
                "backbone must expose the per-term layout of the next-state target"
            )
        for name, start, stop in term_ranges:
            value = group_weights.get(str(name), 1.0)
            if value != 1.0:
                weights[int(start) : int(stop)] = value
        return weights

    def _root_pose_weight_vector(self, reference, group_weights):
        weights = torch.ones(
            SPRED_ROOT_POSE_DIM, device=reference.device, dtype=reference.dtype
        )
        weights[:SPRED_ROOT_POSITION_DIM] = group_weights.get(
            self.ROOT_POSITION_GROUP, 1.0
        )
        weights[SPRED_ROOT_POSITION_DIM:] = group_weights.get(
            self.ROOT_ROTATION_GROUP, 1.0
        )
        return weights

    def forward(self, loss_inputs):
        prediction = loss_inputs["decoded_outputs"][self.decoder_name][self.prediction_key]
        # Prefer the noise-free next-state target (clean auxiliary observation
        # terms): the policy observation group is corrupted during training, and
        # using it as a label would inject observation noise into the regression
        # target while the root-pose part is already clean.
        clean_state = (
            loss_inputs.get("s_obs_target", None) if self.target_dim is None else None
        )
        state = clean_state if clean_state is not None else loss_inputs["s_obs"]
        if (
            clean_state is None
            and self.target_dim is None
            and not self._warned_noisy_target
        ):
            self._warned_noisy_target = True
            logger.warning(
                "{}: using the corrupted policy observation as the next-state target; "
                "add the clean terms to the auxiliary observation group to remove the "
                "observation noise from the label.",
                self.prediction_key,
            )
        indices, target_dim = self._resolve_target_indices(
            state, loss_inputs, clean=clean_state is not None
        )
        root_pose = None
        if loss_inputs.get("s_pred_root_pose", False):
            root_pose = loss_inputs.get("s_obs_root_pose", None)
            if root_pose is None:
                raise ValueError(
                    "s_pred_root_pose is enabled but loss_inputs['s_obs_root_pose'] "
                    "is unavailable; the environment must expose the auxiliary "
                    "robot root pose observation"
                )
            root_pose = root_pose.to(device=prediction.device, dtype=prediction.dtype)
            if root_pose.shape[-1] != 7:
                raise ValueError(
                    "s_obs_root_pose must be [pos(3) | quat wxyz(4)], got "
                    f"{tuple(root_pose.shape)}"
                )
        expected_dim = target_dim + (SPRED_ROOT_POSE_DIM if root_pose is not None else 0)
        if prediction.shape[-1] != expected_dim:
            raise ValueError(
                f"{self.prediction_key} has {prediction.shape[-1]} features; "
                f"expected {expected_dim}"
                + (
                    " (state target {} + root-pose delta {})".format(
                        target_dim, SPRED_ROOT_POSE_DIM
                    )
                    if root_pose is not None
                    else ""
                )
            )
        sequence_length = prediction.shape[1]
        if sequence_length < 2:
            return prediction.sum() * 0.0
        valid = _next_frame_prediction_mask(
            loss_inputs, sequence_length, prediction.device
        )
        if not valid.any():
            return prediction.sum() * 0.0
        state_prediction = prediction[:, :-1, :target_dim]
        state_target = state[:, 1:] if indices is None else state[:, 1:, indices]
        root_prediction = root_target = None
        if root_pose is not None:
            root_prediction = prediction[:, :-1, target_dim:]
            root_target = root_pose_delta(root_pose[:, :-1], root_pose[:, 1:])

        has_weights = bool(self.term_weights or self.target_shares or self.root_pose_weights)
        # The root-pose block must never be silently dropped: with a 73-d head and
        # no explicit weights, fall back to the block-mean form (all lambdas 1.0)
        # instead of the historical state-only mean.
        reduction = self.reduction or (
            "weighted_mean"
            if has_weights
            else ("block_mean" if root_pose is not None else "mean")
        )
        if reduction == "mean":
            # Default path: keep the historical unweighted reduction bit-identical.
            per_frame_mse = (state_prediction - state_target).square().mean(dim=-1)
            return per_frame_mse[valid].mean()
        group_weights = self._resolve_group_weights(
            self._state_terms(loss_inputs), root_pose is not None
        )
        if reduction == "block_mean":
            # Per-group mean squared error, weighted by lambda_b and normalised by
            # sum(lambda_b). Every group keeps its own gradient scale, so boosting
            # the millimetre-scale root translation cannot starve the others.
            terms = loss_inputs.get("s_obs_term_ranges", None)
            if terms and self.target_dim is None:
                blocks = [(str(name), int(start), int(stop)) for name, start, stop in terms]
            else:
                # ``target_dim`` forces the legacy first-N target, whose layout need
                # not agree with the recorded observation terms; treat it as one
                # block so the slices can never run past the target.
                if self.target_dim is not None and (self.term_weights or self.target_shares):
                    logger.warning(
                        "SPredLoss: per-term weights are ignored because target_dim={} "
                        "forces the legacy first-N next-state target.",
                        self.target_dim,
                    )
                blocks = [("state", 0, target_dim)]
            total = state_prediction.new_zeros(())
            lambda_sum = state_prediction.new_zeros(())
            metrics = {}
            for name, start, stop in blocks:
                lam = float(group_weights.get(name, 1.0))
                if lam == 0.0:
                    continue
                per_frame = (
                    state_prediction[..., start:stop] - state_target[..., start:stop]
                ).square().mean(dim=-1)
                block_mse = per_frame[valid].mean()
                total = total + lam * block_mse
                lambda_sum = lambda_sum + lam
                metrics[name] = float(block_mse.detach())
            if root_prediction is not None:
                for name, start, stop in (
                    (self.ROOT_POSITION_GROUP, 0, SPRED_ROOT_POSITION_DIM),
                    (self.ROOT_ROTATION_GROUP, SPRED_ROOT_POSITION_DIM, SPRED_ROOT_POSE_DIM),
                ):
                    lam = float(group_weights.get(name, 1.0))
                    if lam == 0.0:
                        continue
                    per_frame = (
                        root_prediction[..., start:stop] - root_target[..., start:stop]
                    ).square().mean(dim=-1)
                    block_mse = per_frame[valid].mean()
                    total = total + lam * block_mse
                    lambda_sum = lambda_sum + lam
                    metrics[name] = float(block_mse.detach())
            self.last_group_mse = metrics
            return total / lambda_sum.clamp(min=1e-9)

        state_weights = self._state_weight_vector(
            target_dim, state_prediction, loss_inputs, group_weights
        )
        numerator = ((state_prediction - state_target).square() * state_weights).sum(dim=-1)
        denominator = state_weights.sum()
        if root_pose is not None:
            root_weights = self._root_pose_weight_vector(
                state_prediction, group_weights
            )
            numerator = numerator + (
                (root_prediction - root_target).square() * root_weights
            ).sum(dim=-1)
            denominator = denominator + root_weights.sum()
        per_frame_mse = numerator / denominator.clamp(min=1e-9)
        return per_frame_mse[valid].mean()


# =============================================================================
# G1-Anchor Latent Alignment Loss (star topology)
# =============================================================================


# =============================================================================
# Re-Encoded G1-Anchor Cycle Consistency Loss
# =============================================================================


class ReencodedG1AnchorLatentLoss(nn.Module):
    """Loss that compares re-encoded latents from g1_kin output with the original token.

    g1_kin decoder output → g1_anchor_encoder → token' vs original input token.
    This is the cycle consistency loss — ensures the reconstructed g1_anchor
    motion can be encoded back to the same latent space.
    """  # noqa: D205

    def __init__(self, loss_type="mse", **kwargs):  # noqa: ARG002
        super().__init__()
        self.loss_type = loss_type

    def forward(self, loss_inputs):
        reencoded_g1_anchor_latents = loss_inputs.get("reencoded_g1_anchor_latents")
        encoded_latents = loss_inputs["encoded_latents"]
        encoder_masks = loss_inputs["encoder_masks"]

        g1_anchor_latents = encoded_latents.get("g1_anchor")
        if g1_anchor_latents is None or g1_anchor_latents.shape[0] == 0:
            return torch.tensor(0.0, device=next(iter(encoded_latents.values())).device)

        if reencoded_g1_anchor_latents is None or reencoded_g1_anchor_latents.shape[0] == 0:
            return torch.tensor(0.0, device=g1_anchor_latents.device)

        loss_start_index = loss_inputs.get("loss_start_index", 0)
        if loss_start_index:
            batch_size = loss_inputs["batch_size"]
            seq_len = loss_inputs["seq_len"]
            valid_flat = (
                torch.arange(seq_len, device=g1_anchor_latents.device)[None, :]
                .expand(batch_size, -1)
                .reshape(-1)
                >= loss_start_index
            )
            g1_anchor_latents = g1_anchor_latents[valid_flat]
            reencoded_g1_anchor_latents = reencoded_g1_anchor_latents[valid_flat]

        # Align re-encoded latents with original g1_anchor latents
        n_match = min(g1_anchor_latents.shape[0], reencoded_g1_anchor_latents.shape[0])
        anchor_lat = g1_anchor_latents[:n_match]
        reencoded_lat = reencoded_g1_anchor_latents[:n_match]

        if self.loss_type == "mse":
            loss = F.mse_loss(reencoded_lat, anchor_lat)
        elif self.loss_type == "l1":
            loss = F.l1_loss(reencoded_lat, anchor_lat)
        elif self.loss_type == "huber":
            loss = F.huber_loss(reencoded_lat, anchor_lat)
        elif self.loss_type == "cosine":
            cosine_sim = F.cosine_similarity(reencoded_lat, anchor_lat, dim=-1)
            loss = (1 - cosine_sim).mean()
        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

        return loss
