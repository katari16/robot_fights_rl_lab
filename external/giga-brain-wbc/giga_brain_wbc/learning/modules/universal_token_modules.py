from __future__ import annotations

from loguru import logger
import numpy as np
import torch
from torch import nn
from giga_brain_wbc.learning.losses.token_losses import SPRED_ROOT_POSE_DIM
from giga_brain_wbc.learning.utils import common
from giga_brain_wbc.utils.obs_utils import build_term_indices


class UniversalTokenModule(nn.Module):
    """Masked reference encoding with continuous control and FSQ reconstruction."""

    def __init__(
        self, env_config, algo_config, obs_dim_dict=None, module_dim_dict=None,
        proprioception_features=("actor_obs",), num_fsq_levels=32, fsq_level_list=32,
        max_num_tokens=2, num_future_frames=10, quantizer=None,
        encoders=None, decoders=None, aux_loss_func=None, aux_loss_coef=None,
        encoder_sample_probs=None, reencode_g1_anchor=True, state_exclude_terms=("actions",),
        s_pred_root_pose=None, aux_obs_group="aux", aux_root_pose_term="robot_root_pose_w",
    ):
        super().__init__()
        if list(encoders) != ["g1_anchor"] or set(decoders) != {"g1_dyn", "g1_kin"}:
            raise ValueError("Expected one masked reference encoder and action/reconstruction decoders")
        if encoder_sample_probs is not None or quantizer is None:
            raise ValueError("The reference encoder uses all samples and requires an FSQ quantizer")
        self.env_config = env_config
        self.algo_config = algo_config
        self.encoders_cfg = encoders
        self.decoders_cfg = decoders
        self.reencode_g1_anchor = reencode_g1_anchor
        self.tokenizer_obs_dims = env_config.obs.group_obs_dims["tokenizer"]
        self.tokenizer_obs_names = env_config.obs.group_obs_names["tokenizer"]
        self.obs_dim_dict = obs_dim_dict or env_config.robot.algo_obs_dim_dict
        self.proprioception_features = proprioception_features
        self.state_exclude_terms = tuple(state_exclude_terms or ())
        (
            self.proprioception_state_indices,
            self.proprioception_state_term_ranges,
        ) = self._resolve_proprioception_state_indices()
        # Optional next-frame robot root-pose target (3-d position + 6-d rotation).
        # The switch lives in the environment config so the observation term and
        # the head width cannot be configured independently by accident.
        self.aux_obs_group = str(aux_obs_group)
        self.aux_root_pose_term = str(aux_root_pose_term)
        self.s_pred_root_pose = self._resolve_s_pred_root_pose(s_pred_root_pose)
        self.s_pred_root_pose_slice = None
        if self.s_pred_root_pose:
            if self.proprioception_state_indices is None:
                # The next-state target cannot be built without the resolved policy
                # layout, so the extended head would never get a valid state target.
                raise ValueError(
                    "s_pred_root_pose=True requires the resolved policy observation "
                    "layout (group_obs_names/group_obs_dims['policy']); it is "
                    "unavailable for this environment config. Fix the recorded layout "
                    "or set manager_env.config.s_pred_root_pose=false."
                )
            self.s_pred_root_pose_slice = self._resolve_aux_root_pose_slice()
        self.actions_dim = env_config.robot.actions_dim
        self.num_future_frames = num_future_frames
        self.token_dim = num_fsq_levels
        self.max_num_tokens = max_num_tokens
        self.token_total_dim = num_fsq_levels * max_num_tokens
        levels = [fsq_level_list] * num_fsq_levels if isinstance(fsq_level_list, int) else fsq_level_list
        self.quantizer = common.custom_instantiate(quantizer, levels=levels, _resolve=False)
        self.aux_loss_func = nn.ModuleDict({
            name: common.custom_instantiate(cfg, _resolve=False)
            for name, cfg in (aux_loss_func or {}).items()
        })
        self.aux_loss_coef = aux_loss_coef or {}
        self.encoders_to_iterate = ["g1_anchor"]
        encoder = encoders["g1_anchor"]
        self.encoder_input_features = {"g1_anchor": encoder.inputs}
        self.encoder_input_mask_configs = {"g1_anchor": encoder.input_mask}
        params = encoder.params.copy()
        params.input_dim = sum(self.tokenizer_obs_dims[key][-1] for key in encoder.inputs)
        params.output_dim = self.token_dim
        self.encoders = nn.ModuleDict({"g1_anchor": common.custom_instantiate(params, _resolve=False)})
        feature_dims = {
            "proprioception": sum(self.obs_dim_dict[k] for k in proprioception_features),
            "token": self.token_dim, "token_flattened": self.token_total_dim,
            "action": self.actions_dim,
        }
        feature_dims.update({k: v[-1] for k, v in self.tokenizer_obs_dims.items()})
        # Next-state prediction width: every proprioceptive term except
        # `state_exclude_terms` (the previous action). Falls back to
        # "proprioception minus action" when the per-term layout is unknown.
        self.proprioception_state_dim = (
            len(self.proprioception_state_indices)
            if self.proprioception_state_indices is not None
            else int(feature_dims["proprioception"]) - int(self.actions_dim)
        )
        # The optional root-pose delta is appended AFTER the state block, so all
        # existing s_pred indices stay stable (0..63 unchanged).
        self.s_pred_dim = self.proprioception_state_dim + (
            SPRED_ROOT_POSE_DIM if self.s_pred_root_pose else 0
        )
        feature_dims["s_pred"] = self.s_pred_dim
        # Noise-free next-state target: the auxiliary observation group carries
        # clean copies of the policy state terms (same functions, no corruption).
        # Without them the loss falls back to the noisy policy observation.
        self.clean_state_ranges = (
            self._resolve_clean_state_ranges()
            if self.proprioception_state_indices is not None
            else None
        )
        if self.clean_state_ranges is None:
            logger.warning(
                "No noise-free next-state target found: the '{}' observation group "
                "does not provide clean copies of every policy state term. The s_pred "
                "target will use the (corrupted) policy observation; add the clean "
                "terms to manager_env.observations.aux to fix that.",
                self.aux_obs_group,
            )
        self.decoders = nn.ModuleDict()
        self.decoder_input_features = {}
        self.decoder_output_features = {}
        self.decoder_output_feature_dims = {}
        for name, cfg in decoders.items():
            params = cfg.params.copy()
            configured_dims = cfg.get("output_dims", {})
            # ``null`` entries are derived from the observation layout.
            dims = {
                k: (
                    configured_dims[k]
                    if configured_dims.get(k, None) is not None
                    else feature_dims[k]
                )
                for k in cfg.outputs
            }
            if (
                self.proprioception_state_indices is not None
                and int(dims.get("s_pred", self.s_pred_dim)) != self.s_pred_dim
            ):
                # An explicit head width that disagrees with the observation
                # layout means the caller wants the legacy "first N dims" target,
                # e.g. to resume a checkpoint trained before the layout-driven
                # target existed (weights and optimizer state must keep matching).
                # The root-pose extension cannot survive that contract, so it is
                # disabled together with the layout-driven target.
                logger.warning(
                    "s_pred head explicitly configured to {} but the policy layout "
                    "selects {} state features; using the legacy first-N next-state "
                    "target. Set output_dims.s_pred: null to follow the layout.",
                    int(dims["s_pred"]),
                    self.s_pred_dim,
                )
                self.proprioception_state_indices = None
                self.proprioception_state_term_ranges = None
                self.proprioception_state_dim = int(dims["s_pred"])
                self.s_pred_root_pose = False
                self.s_pred_root_pose_slice = None
                self.s_pred_dim = self.proprioception_state_dim
                feature_dims["s_pred"] = self.s_pred_dim
            params.input_dim = sum(feature_dims[k] for k in cfg.inputs)
            params.output_dim = sum(dims.values())
            if name == "g1_dyn":
                params.primary_output_dim = dims["action"]
                params.output_head_dims = list(dims.values())
            self.decoders[name] = common.custom_instantiate(params, _resolve=False)
            self.decoder_input_features[name] = cfg.inputs
            self.decoder_output_features[name] = cfg.outputs
            self.decoder_output_feature_dims[name] = dims
        self._last_encoded_tokens = None
        self._last_encoded_latents = None

    def _resolve_proprioception_state_indices(self):
        """Indices of the next-state target inside the flattened proprioception input.

        Derived from the recorded per-term layout of the policy observation group
        (``env_config.obs.group_obs_names.policy`` / ``group_obs_dims.policy``), so
        every state term (including ``gravity_dir``) is kept and only
        ``state_exclude_terms`` (the previous action) is dropped. This stays
        correct whether optional terms such as ``body_lin_acc`` are enabled or not.

        Returns:
            Tuple ``(indices, term_ranges)``. ``indices`` indexes the concatenated
            proprioception vector; ``term_ranges`` is a list of
            ``(term_name, start, stop)`` offsets into the *selected* next-state
            target (so per-term loss weights can be resolved by name). Both are
            ``None`` when the layout is unavailable (legacy configs, non-policy
            proprioception input, or a layout that does not add up).
        """
        if tuple(self.proprioception_features) != ("actor_obs",):
            return None, None
        getter = getattr(self.env_config, "get", None)
        if getter is None:
            return None, None
        obs_cfg = getter("obs", None)
        if not obs_cfg:
            return None, None
        names = (obs_cfg.get("group_obs_names", None) or {}).get("policy", None)
        dims = (obs_cfg.get("group_obs_dims", None) or {}).get("policy", None)
        total_dim = self.obs_dim_dict.get("actor_obs", None) if hasattr(self.obs_dim_dict, "get") else None
        indices = build_term_indices(
            names,
            dims,
            exclude_terms=self.state_exclude_terms,
            total_dim=total_dim,
        )
        if indices is None and names and dims:
            logger.warning(
                "Could not resolve the policy observation layout "
                f"(names={list(names)}, dims={[tuple(d) for d in dims]}); "
                "falling back to the first-N next-state target."
            )
        if indices is None:
            return None, None
        term_ranges = self._build_state_term_ranges(names, dims)
        if term_ranges is not None:
            # ``term_ranges`` indexes the *compressed* next-state target
            # (``state[:, 1:, indices]``), so only the total length has to agree.
            covered = term_ranges[-1][2] if term_ranges else 0
            if covered != len(indices):
                logger.warning(
                    "The per-term layout covers {} of the {} next-state features; "
                    "per-term loss weights will be unavailable.",
                    covered,
                    len(indices),
                )
                term_ranges = None
        return indices, term_ranges

    def _build_state_term_ranges(self, names, dims):
        """Offsets of every kept policy term inside the *compressed* next-state target.

        The next-state target is ``state[:, 1:, indices]``: excluded terms (the
        previous action) are dropped entirely, so the offsets must be accumulated
        over the kept terms only. (Accumulating over every term - as the first
        version did - yields offsets in the original observation space, which
        silently point past the end of the 64-d target.)
        """
        term_shapes = self._term_shapes(names, dims)
        if not term_shapes:
            return None
        exclude = set(self.state_exclude_terms or ())
        ranges = []
        offset = 0
        for name, shape in term_shapes:
            size = self._shape_size(shape)
            if name in exclude:
                continue
            ranges.append((name, offset, offset + size))
            offset += size
        return ranges or None

    @staticmethod
    def _normalise_shape(value):
        """Coerce a recorded observation dim into a tuple of ints.

        ``group_obs_dims`` is recorded by the environment as ints for some groups
        and (after OmegaConf round-trips) as strings or scalars for others, so the
        reader must accept ``7``, ``"7"``, ``[7]`` and ``(7,)`` alike.
        """
        if value is None:
            return ()
        if isinstance(value, (int, np.integer)):
            return (int(value),)
        if isinstance(value, str):
            text = value.strip()
            return (int(text),) if text.lstrip("-").isdigit() else ()
        shape = []
        for item in value:
            if isinstance(item, (int, np.integer)):
                shape.append(int(item))
            elif isinstance(item, str) and item.strip().lstrip("-").isdigit():
                shape.append(int(item.strip()))
        return tuple(shape)

    @classmethod
    def _shape_size(cls, value) -> int:
        """Number of scalars in an observation term (broadcast dims included)."""
        shape = cls._normalise_shape(value)
        return int(np.prod(shape)) if shape else 1

    @classmethod
    def _term_shapes(cls, names, dims):
        """Normalise a recorded observation layout into ``[(name, shape), ...]``.

        ``group_obs_dims`` entries are either a list of per-term shapes (same
        order as ``names``) or a dict keyed by term name, depending on whether
        the observation group uses ``concatenate_terms``.
        """
        if not names or dims is None:
            return []
        name_list = [str(name) for name in list(names)]
        if hasattr(dims, "items"):
            by_name = {str(key): cls._normalise_shape(value) for key, value in dims.items()}
            return [(name, by_name[name]) for name in name_list if name in by_name]
        return list(zip(name_list, [cls._normalise_shape(dim) for dim in list(dims)]))

    def _resolve_s_pred_root_pose(self, explicit):
        """Whether the s_pred head appends the next-frame root-pose target.

        An explicit constructor argument wins; otherwise the switch is read from
        the environment config (``manager_env.config.s_pred_root_pose``), which
        keeps it next to the observation group that feeds the target.
        """
        if explicit is not None:
            return bool(explicit)
        getter = getattr(self.env_config, "get", None)
        if getter is None:
            return False
        return bool(getter("s_pred_root_pose", False))

    def _resolve_clean_state_ranges(self):
        """Aux-group slices of the noise-free copies of the next-state policy terms.

        Returns ``[(policy_term_name, target_start, target_stop, aux_start, aux_stop), ...]``
        in policy declaration order (the previous action excluded), or ``None``
        when the auxiliary group does not mirror every state term with the same
        width. The target offsets are the same offsets the per-term loss ranges
        use, so the clean target has exactly the layout of the legacy next-state
        target.
        """
        getter = getattr(self.env_config, "get", None)
        obs_cfg = getter("obs", None) if getter is not None else None
        if not obs_cfg:
            return None
        names = (obs_cfg.get("group_obs_names", None) or {}).get("policy", None)
        dims = (obs_cfg.get("group_obs_dims", None) or {}).get("policy", None)
        aux_names = (obs_cfg.get("group_obs_names", None) or {}).get(
            self.aux_obs_group, None
        )
        aux_dims = (obs_cfg.get("group_obs_dims", None) or {}).get(
            self.aux_obs_group, None
        )
        if not (names and dims and aux_names and aux_dims):
            return None
        aux_map = {}
        aux_offset = 0
        for name, shape in self._term_shapes(aux_names, aux_dims):
            size = self._shape_size(shape)
            aux_map[str(name)] = (aux_offset, aux_offset + size)
            aux_offset += size
        exclude = set(self.state_exclude_terms or ())
        ranges = []
        target_offset = 0
        for name, shape in self._term_shapes(names, dims):
            size = self._shape_size(shape)
            if name in exclude:
                continue
            aux_range = aux_map.get(str(name))
            if aux_range is None:
                return None
            aux_start, aux_stop = aux_range
            if aux_stop - aux_start != size:
                return None
            ranges.append(
                (str(name), target_offset, target_offset + size, aux_start, aux_stop)
            )
            target_offset += size
        return ranges or None

    def _extract_clean_state_target(self, input_data):
        """Concatenate the clean next-state terms in policy order (or ``None``)."""
        if not self.clean_state_ranges:
            return None
        raw = input_data.get(self.aux_obs_group, None)
        if raw is None:
            return None
        needed = max(stop for _, _, _, _, stop in self.clean_state_ranges)
        if raw.shape[-1] < needed:
            raise ValueError(
                f"The '{self.aux_obs_group}' observation has {raw.shape[-1]} features; "
                f"the clean next-state target needs at least {needed}."
            )
        return torch.cat(
            [raw[..., start:stop] for _, _, _, start, stop in self.clean_state_ranges],
            dim=-1,
        )

    def _resolve_aux_root_pose_slice(self):
        """Locate the 7-d world root pose inside the flattened auxiliary group."""
        getter = getattr(self.env_config, "get", None)
        obs_cfg = getter("obs", None) if getter is not None else None
        if not obs_cfg:
            raise ValueError(
                "s_pred_root_pose=True requires the environment observation config; "
                "set manager_env.config.s_pred_root_pose=false to disable the feature."
            )
        names = (obs_cfg.get("group_obs_names", None) or {}).get(self.aux_obs_group, None)
        dims = (obs_cfg.get("group_obs_dims", None) or {}).get(self.aux_obs_group, None)
        if not names or not dims:
            raise ValueError(
                f"s_pred_root_pose=True but the environment has no '{self.aux_obs_group}' "
                "observation group. Add the auxiliary observation group to the "
                "observation config (concatenate_terms: false) or set "
                "manager_env.config.s_pred_root_pose=false."
            )
        terms = self._term_shapes(names, dims)
        if not terms:
            raise ValueError(
                f"s_pred_root_pose=True but the '{self.aux_obs_group}' observation "
                "group has no readable term layout; check its group_obs_names/dims "
                "record entries or set manager_env.config.s_pred_root_pose=false."
            )
        offset = 0
        for name, shape in terms:
            size = self._shape_size(shape)
            if name == self.aux_root_pose_term:
                if size != 7:
                    raise ValueError(
                        f"Auxiliary observation term '{self.aux_root_pose_term}' has width "
                        f"{size}; the root-pose target expects [pos(3) | quat wxyz(4)] = 7."
                    )
                return slice(offset, offset + size)
            offset += size
        raise ValueError(
            f"Auxiliary observation term '{self.aux_root_pose_term}' not found in group "
            f"'{self.aux_obs_group}' (have {[name for name, _ in terms]}); the group must "
            "use concatenate_terms: false so term names are available."
        )

    def _extract_root_pose_obs(self, input_data):
        """Slice the 7-d world root pose out of the flattened auxiliary observation."""
        if self.s_pred_root_pose_slice is None:
            return None
        raw = input_data.get(self.aux_obs_group, None)
        if raw is None:
            raise ValueError(
                f"s_pred_root_pose is enabled but the policy input has no "
                f"'{self.aux_obs_group}' observation; check that the observation "
                "group reaches the actor forward pass."
            )
        aux_slice = self.s_pred_root_pose_slice
        if raw.shape[-1] < aux_slice.stop:
            raise ValueError(
                f"The '{self.aux_obs_group}' observation has {raw.shape[-1]} features; "
                f"the root-pose slice needs at least {aux_slice.stop}."
            )
        return raw[..., aux_slice.start : aux_slice.stop]

    def _create_frame_and_token_masks(self, tokenizer_obs):
        return None, None


    def parse_tokenizer_obs(self, input_data):
        """Split the flat tokenizer observation tensor into a named dict.

        The tokenizer observation is stored as a single concatenated vector in
        ``input_data["tokenizer"]``.  This method reshapes each slice back to
        its original multi-dimensional form using the dimension metadata from
        ``env_config``.

        Args:
            input_data: Dict containing ``"tokenizer"`` key with shape
                ``(..., total_tokenizer_dim)``.

        Returns:
            Dict mapping observation name to tensor with shape
            ``(*batch_dims, *obs_dims)`` for each registered tokenizer
            observation.
        """
        tokenizer_obs = input_data["tokenizer"]
        tokenizer_obs_dict = {}
        index = 0
        for name in self.tokenizer_obs_names:
            dims = tuple(self.tokenizer_obs_dims[name])
            all_dim = np.prod(self.tokenizer_obs_dims[name])
            tokenizer_obs_dict[name] = tokenizer_obs[..., index : index + all_dim].reshape(
                tokenizer_obs.shape[:-1] + dims
            )
            index += all_dim
        assert index == tokenizer_obs.shape[-1], f"{index=}, {tokenizer_obs.shape[-1]=}"
        return tokenizer_obs_dict


    def create_encoder_masks(self, tokenizer_obs):
        return {"g1_anchor": None}


    def assemble_all_tokens(self, encoded_tokens, encoder_masks, batch_size, seq_len):
        token = encoded_tokens["g1_anchor"]
        return token.view(batch_size, seq_len, *token.shape[1:])


    def _encode_single(
        self,
        encoder_name,
        tokenizer_obs,
        encoder_mask=None,
        frame_mask=None,
        apply_input_mask=True,
    ):
        """Apply the information mask after observation noise, then encode."""
        encoder = self.encoders[encoder_name]
        input_features = self.encoder_input_features[encoder_name]

        obs_list = [tokenizer_obs[key] for key in input_features]

        # Optional feature-block masking for a single shared encoder.  The
        # selector is an integer observation (Masked uses 0..3), and each
        # feature declares the greatest selector value for which it remains
        # visible.  Applying this after observation corruption guarantees that
        # masked blocks are exact zeros rather than noise around zero.
        input_mask_config = self.encoder_input_mask_configs.get(encoder_name)
        if input_mask_config is not None and apply_input_mask:
            selector_key = input_mask_config["selector"]
            selector = tokenizer_obs[selector_key].long()
            max_visible_type = input_mask_config["max_visible_type"]
            masked_obs_list = []
            for feature_name, obs in zip(input_features, obs_list):
                if feature_name not in max_visible_type:
                    raise KeyError(
                        f"Encoder '{encoder_name}' input_mask has no rule for "
                        f"feature '{feature_name}'"
                    )
                visible = selector <= int(max_visible_type[feature_name])
                while visible.ndim < obs.ndim:
                    visible = visible.unsqueeze(-1)
                masked_obs_list.append(obs * visible.to(dtype=obs.dtype))
            obs_list = masked_obs_list
        encoder_input = torch.cat(obs_list, dim=-1)
        encoder_input = encoder_input.view(-1, *encoder_input.shape[2:])

        if encoder_mask is not None:
            encoder_input = encoder_input[encoder_mask]
        return encoder(encoder_input)


    def encode(
        self,
        encoder_name,
        tokenizer_obs,
        encoder_mask=None,
        no_quantization=False,
        frame_mask=None,
        apply_input_mask=True,
    ):
        """Encode using the specified encoder, with optional FSQ quantization.

        Args:
            encoder_name: Name of the base encoder to use
            tokenizer_obs: Dictionary of tokenizer observations
            encoder_mask: Optional mask for selecting specific samples
            no_quantization: If True, skip quantization and return raw latent
            frame_mask: Optional [B*seq, max_frames] bool mask for variable frame support
            apply_input_mask: If False, bypass the encoder's semantic feature
                mask. This is used when cycle-reencoding a decoder output that
                already represents the complete clean target.

        Returns:
            If no_quantization: latent tensor
            Otherwise: (encoded_tokens, latent) tuple
        """
        # Get base encoder latent
        latent = self._encode_single(
            encoder_name,
            tokenizer_obs,
            encoder_mask,
            frame_mask=frame_mask,
            apply_input_mask=apply_input_mask,
        )

        if no_quantization:
            return latent

        # quantize using quantizer
        if self.quantizer is not None:
            quantized_codes, _ = self.quantizer(latent)
            encoded_tokens = quantized_codes.contiguous()
        else:
            encoded_tokens = latent
        return encoded_tokens, latent


    def decode(
        self,
        decoder_name,
        decode_input_dict,
        token_mask=None,
        episode_attnmask=None,
        use_cache=False,
        reset_mask=None,
        kv_prefix_len=0,
        kv_prefix_state=None,
        kv_prefix_dones=None,
    ):
        """Run a single named decoder and split its output by feature.

        Concatenates the decoder's declared input features from
        ``decode_input_dict``, passes them through the decoder network
        (optionally supplying ``external_cond`` and ``token_mask``), then
        slices the output back into a per-feature dict.

        Args:
            decoder_name: Key into ``self.decoders`` and associated metadata.
            decode_input_dict: Dict containing at least the keys declared in
                the decoder's ``inputs`` and ``conds`` config entries.
                Common keys include ``"token"``, ``"token_flattened"``, and
                ``"proprioception"``.
            token_mask: Optional ``(B*seq, max_tokens)`` bool mask for
                variable-length token sequences.  Only forwarded to decoders
                that declare mask features.

        Returns:
            Dict mapping output feature name to the corresponding slice of the
            decoder output tensor, e.g.
            ``{"action": Tensor(..., action_dim)}``.
        """
        decoder = self.decoders[decoder_name]
        input_features = self.decoder_input_features[decoder_name]
        output_feature_dims = self.decoder_output_feature_dims[decoder_name]
        decoder_input = torch.cat([decode_input_dict[key] for key in input_features], dim=-1)

        # Build optional kwargs for the decoder call
        kwargs = {}
        if episode_attnmask is not None:
            kwargs["episode_attnmask"] = episode_attnmask
        if kv_prefix_len and getattr(decoder, "is_transformer_decoder", False):
            kwargs["kv_prefix_len"] = kv_prefix_len
        if kv_prefix_state is not None and getattr(decoder, "is_transformer_decoder", False):
            kwargs["kv_prefix_state"] = kv_prefix_state
            kwargs["kv_prefix_dones"] = kv_prefix_dones
        if use_cache and hasattr(decoder, "forward_step"):
            output = decoder.forward_step(decoder_input, reset_mask=reset_mask, **kwargs)
        else:
            output = decoder(decoder_input, **kwargs)

        # parse output
        output_dict = {}
        index = 0
        for key, dim in output_feature_dims.items():
            output_dict[key] = output[..., index : index + dim]
            index += dim
        assert index == output.shape[-1], f"{index=}, {output.shape[-1]=}"

        return output_dict


    def reset_cache(self, reset_mask=None):
        for decoder in self.decoders.values():
            if hasattr(decoder, "reset_cache"):
                decoder.reset_cache(reset_mask)


    def get_cache_state(self, decoder_name="g1_dyn"):
        if decoder_name not in self.decoders:
            return None
        decoder = self.decoders[decoder_name]
        if not hasattr(decoder, "get_cache_state"):
            return None
        return decoder.get_cache_state()


    def rollout_step(
        self,
        input_data,
        reset_mask=None,
        return_dict=False,
        **kwargs,  # noqa: ARG002
    ):
        input_data = input_data.copy()
        for key, value in list(input_data.items()):
            if value.ndim == 2:
                input_data[key] = value.unsqueeze(1)
        batch_size, seq_len = input_data["actor_obs"].shape[:2]
        if seq_len != 1:
            return self.forward(
                input_data,
                return_dict=return_dict,
                **kwargs,
            )

        tokenizer_obs = self.parse_tokenizer_obs(input_data)
        proprioception_input = torch.cat(
            [input_data[key] for key in self.proprioception_features], dim=-1
        )
        frame_mask, token_mask = self._create_frame_and_token_masks(tokenizer_obs)
        encoder_masks = self.create_encoder_masks(tokenizer_obs)

        encoded_tokens = {}
        encoded_latents = {}

        for encoder_name in self.encoders_to_iterate:
            encoder_mask = encoder_masks[encoder_name]
            encoded_tokens[encoder_name], encoded_latents[encoder_name] = self.encode(
                encoder_name,
                tokenizer_obs,
                encoder_mask,
                frame_mask=frame_mask,
            )

        all_tokens_quantized = self.assemble_all_tokens(
            encoded_tokens, encoder_masks, batch_size, seq_len
        )
        all_tokens_raw = self.assemble_all_tokens(
            encoded_latents, encoder_masks, batch_size, seq_len
        )


        self._last_encoded_tokens = {k: v.detach().cpu() for k, v in encoded_tokens.items()}
        self._last_encoded_latents = {k: v.detach().cpu() for k, v in encoded_latents.items()}
        self._last_full_latent_flat = all_tokens_raw.detach().view(
            *all_tokens_raw.shape[:-2], -1
        )

        decode_input_dict = {
            "token": all_tokens_quantized,
            "token_flattened": all_tokens_raw.view(*all_tokens_raw.shape[:-2], -1),
            "proprioception": proprioception_input,
        }
        decode_input_dict.update(tokenizer_obs)

        if "g1_dyn" not in self.decoders:
            return None
        decoded_outputs = {
            "g1_dyn": self.decode(
                "g1_dyn",
                decode_input_dict,
                token_mask=token_mask,
                use_cache=True,
                reset_mask=reset_mask,
            )
        }
        action_mean = decoded_outputs["g1_dyn"]["action"]

        if return_dict:
            return {
                "action_mean": action_mean,
                "aux_losses": {},
                "aux_loss_coef": self.aux_loss_coef,
                "decoded_outputs": decoded_outputs,
                "tokenizer_obs": tokenizer_obs,
                "encoder_masks": encoder_masks,
                "encoded_tokens": encoded_tokens,
                "encoded_latents": encoded_latents,
            }
        return action_mean


    def forward(  # noqa: D417
        self,
        input_data,
        compute_aux_loss=False,
        return_dict=False,
        **kwargs,  # noqa: ARG002
    ):
        """Encode references and decode actions, with optional auxiliary losses."""
        # parse tokenizer obs
        batch_size, seq_len = input_data["actor_obs"].shape[:2]
        tokenizer_obs = self.parse_tokenizer_obs(input_data)
        proprioception_input = torch.cat(
            [input_data[key] for key in self.proprioception_features], dim=-1
        )


        # Variable frame masks
        frame_mask, token_mask = self._create_frame_and_token_masks(tokenizer_obs)

        # encode motion using all available encoders
        encoder_masks = self.create_encoder_masks(tokenizer_obs)
        encoded_tokens = {}
        encoded_latents = {}
        for encoder_name in self.encoders_to_iterate:
            encoded_tokens[encoder_name], encoded_latents[encoder_name] = self.encode(
                encoder_name,
                tokenizer_obs,
                encoder_masks[encoder_name],
                frame_mask=frame_mask,
            )

        # =========================================================================
        # g1_anchor all-envs latent computation (common to both modes)
        # =========================================================================
        # Save masked raw latents BEFORE g1_anchor all-envs replacement.
        # These are used to assemble the raw (unquantized) token tensor for
        # the g1_dyn decoder, ensuring the action policy receives continuous
        # latent information without quantization loss.
        encoded_latents_for_assembly = {
            k: v for k, v in encoded_latents.items()
        }
        # g1_anchor always runs on ALL envs for latent alignment loss and
        # cycle consistency loss.  The all-envs raw latents replace
        # encoded_latents["g1_anchor"] so aux loss functions see full coverage.
        if "g1_anchor" in self.encoders_to_iterate:
            # encode() with no_quantization=True returns latent only (not tuple)
            g1_anchor_all_latents = self.encode(
                "g1_anchor",
                tokenizer_obs,
                encoder_mask=None,  # all envs
                no_quantization=True,
                frame_mask=frame_mask,
            )
            encoded_latents["g1_anchor"] = g1_anchor_all_latents

        # Assemble quantized tokens → g1_kin decoder (reconstruction path)
        all_tokens_quantized = self.assemble_all_tokens(
            encoded_tokens, encoder_masks, batch_size, seq_len
        )
        # Assemble raw latents → g1_dyn decoder (action policy path)
        all_tokens_raw = self.assemble_all_tokens(
            encoded_latents_for_assembly, encoder_masks, batch_size, seq_len
        )


        # Cache tokens for external access (e.g., by callbacks)
        self._last_encoded_tokens = {k: v.detach().cpu() for k, v in encoded_tokens.items()}
        self._last_encoded_latents = {k: v.detach().cpu() for k, v in encoded_latents.items()}

        # Cache flattened full latent on device for reward computation (token smoothness)
        # Use raw tokens (g1_dyn path) for latent smoothness reward
        self._last_full_latent_flat = all_tokens_raw.detach().view(
            *all_tokens_raw.shape[:-2], -1
        )

        # decode action and motion
        # token (2×32 shaped) → quantized, for g1_kin decoder (reconstruction)
        # token_flattened (64d flat) → raw continuous, for g1_dyn decoder (action)
        decode_input_dict = {
            "token": all_tokens_quantized,
            "token_flattened": all_tokens_raw.view(*all_tokens_raw.shape[:-2], -1),
            "proprioception": proprioception_input,
        }
        decode_input_dict.update(tokenizer_obs)

        decoded_outputs = {}
        decoders_to_run = self.decoders.keys()
        for decoder_name in decoders_to_run:
            decoded_outputs[decoder_name] = self.decode(
                decoder_name,
                decode_input_dict,
                token_mask=token_mask,
                episode_attnmask=kwargs.get("episode_attnmask"),
                kv_prefix_len=kwargs.get("kv_prefix_len", 0),
                kv_prefix_state=kwargs.get("kv_prefix_state"),
                kv_prefix_dones=kwargs.get("kv_prefix_dones"),
            )

        action_mean = decoded_outputs["g1_dyn"]["action"]

        # compute aux losses
        if compute_aux_loss:
            aux_losses = {}

            reencoded_g1_anchor_latents = None
            if (
                self.reencode_g1_anchor
                and "g1_anchor" in self.encoders_to_iterate
                and "g1_kin" in decoded_outputs
            ):
                reencoded_g1_anchor_latents = self.encode(
                    encoder_name="g1_anchor",
                    tokenizer_obs=decoded_outputs["g1_kin"],
                    encoder_mask=None,  # all envs
                    no_quantization=True,
                    # The kinematic decoder produces the complete clean encoder
                    # input. Re-encoding it must be mask-0 semantics and must not
                    # require the rollout's masked_mask_type selector.
                    apply_input_mask=False,
                )

            loss_inputs = {
                "input_data": input_data,
                "tokenizer_obs": tokenizer_obs,
                "encoded_tokens": encoded_tokens,
                "encoded_latents": encoded_latents,
                "encoder_masks": encoder_masks,
                "decoded_outputs": decoded_outputs,
                "action_mean": action_mean,
                "encoders_cfg": self.encoders_cfg,
                "frame_mask": (
                    frame_mask.view(batch_size, seq_len, -1) if frame_mask is not None else None
                ),
                "token_mask": (
                    token_mask.view(batch_size, seq_len, -1) if token_mask is not None else None
                ),
                "decoders_cfg": self.decoders_cfg,
                "reencoded_g1_anchor_latents": reencoded_g1_anchor_latents,
                # New fields for compliance-aware losses
                # Prediction one-step prediction targets. Keep the raw continuous
                # token instead of the FSQ code so training and deployment use
                # the same latent convention.
                "s_obs": proprioception_input,
                # Noise-free next-state target (same term order, same scale, no
                # observation corruption); None falls back to ``s_obs``.
                "s_obs_target": self._extract_clean_state_target(input_data),
                # Term-resolved indices of the next-state target (policy obs minus
                # ``state_exclude_terms``); None means the loss falls back to the
                # legacy first-N slice.
                "s_obs_indices": self.proprioception_state_indices,
                # Per-term offsets into the next-state target, for per-term weights.
                "s_obs_term_ranges": self.proprioception_state_term_ranges,
                # Optional next-frame robot root-pose target (world pose of the
                # robot at every frame, from the non-policy ``aux`` observation
                # group). The loss builds the t -> t+1 delta itself.
                "s_pred_root_pose": self.s_pred_root_pose,
                "s_obs_root_pose": (
                    self._extract_root_pose_obs(input_data)
                    if self.s_pred_root_pose
                    else None
                ),
                "all_tokens_raw": all_tokens_raw,
                "episode_attnmask": kwargs.get("episode_attnmask"),
                "batch_size": batch_size,
                "seq_len": seq_len,
                "loss_start_index": kwargs.get("loss_start_index", 0),
            }

            for loss_name, loss_func in self.aux_loss_func.items():
                aux_losses[loss_name] = loss_func(loss_inputs)

            output = {
                "action_mean": action_mean,
                "aux_losses": aux_losses,
                "aux_loss_coef": self.aux_loss_coef,
                # Exposed for recon trainer (existing RL callers ignore these keys)
                "decoded_outputs": decoded_outputs,
                "tokenizer_obs": tokenizer_obs,
                "encoder_masks": encoder_masks,
                "encoded_tokens": encoded_tokens,
                "encoded_latents": encoded_latents,
                "encoders_cfg": self.encoders_cfg,
                "decoders_cfg": self.decoders_cfg,
            }
        elif return_dict:
            output = {
                "action_mean": action_mean,
                "aux_losses": {},
                "aux_loss_coef": self.aux_loss_coef,
                "decoded_outputs": decoded_outputs,
                "tokenizer_obs": tokenizer_obs,
                "encoder_masks": encoder_masks,
                "encoded_tokens": encoded_tokens,
                "encoded_latents": encoded_latents,
                "encoders_cfg": self.encoders_cfg,
                "decoders_cfg": self.decoders_cfg,
            }
        else:
            output = action_mean
        return output

