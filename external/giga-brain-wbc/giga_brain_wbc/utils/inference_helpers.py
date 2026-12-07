import copy
import os
import torch
from torch import nn
from loguru import logger


def export_universal_token_encoders_as_onnx(
    universal_token_module, path, exported_model_name, batch_size=1
):
    """Export only the ENCODERS of a UniversalTokenModule as ONNX.

    The first prefix value selects the information mask (0 or 1). Three
    padding values preserve the controller input layout.

    Input layout::

        [selector_prefix(4) | tokenizer_observations]

    Args:
        universal_token_module: The UniversalTokenModule instance.
        path: Directory path to save the ONNX model.
        exported_model_name: Name of the exported ONNX file.
        batch_size: Batch size for example input.
    """
    os.makedirs(path, exist_ok=True)
    full_path = os.path.join(path, exported_model_name)

    module = copy.deepcopy(universal_token_module).to("cpu")
    module.eval()

    encoder_names = module.encoders_to_iterate
    if not encoder_names:
        raise ValueError("No encoders found in the module")

    special_keys = {"token", "token_flattened", "proprioception", "action", "meta_action"}

    # Collect only observations that are actually consumed by the exported encoders.
    # encoder_index is purposely excluded — the scalar encoder mode is provided
    # as a separate prefix (example_encoder_index), and the per-env one-hot
    # tensor in the tokenizer observations is never consumed by any encoder.
    all_tokenizer_obs = []

    features_needed = set()
    for enc_name in encoder_names:
        encoder_input_features = module.encoder_input_features[enc_name]
        features_needed.update([f for f in encoder_input_features if f not in special_keys])

    single_masked_encoder = (
        len(encoder_names) == 1
        and module.encoder_input_mask_configs.get(encoder_names[0]) is not None
    )

    for obs_name in module.tokenizer_obs_names:
        if obs_name in features_needed:
            all_tokenizer_obs.append(obs_name)

    required_tokenizer_obs = all_tokenizer_obs

    # Calculate tokenizer input dimension (only required observations)
    tokenizer_feature_dim = 0
    for feature_name in required_tokenizer_obs:
        if feature_name in module.tokenizer_obs_dims:
            feature_dims = module.tokenizer_obs_dims[feature_name]
            tokenizer_feature_dim += torch.prod(torch.tensor(feature_dims)).item()

    example_tokenizer_obs = torch.randn(batch_size, tokenizer_feature_dim, device="cpu")
    # Use 4 slots for encoder_index prefix to match C++ encoder_mode_4 convention
    # (mode value at [0] + 3 zero-padding at [1..3]).
    example_encoder_index = torch.zeros((batch_size, 4), device="cpu")

    class EncodersOnlyWrapper(nn.Module):
        def __init__(self, module, encoder_names, required_tokenizer_obs):
            super().__init__()
            self.module = module
            self.encoder_names = encoder_names
            self.required_tokenizer_obs = required_tokenizer_obs

        def forward(self, obs_dict):
            inputs = obs_dict["actor_obs"]
            # C++ encoder_mode_4 convention: [selector, 0, 0, 0].  The selector is the
            # information mask (0 or 1) for the reference encoder.
            selector = inputs[..., 0].long()
            tokenizer_input = inputs[..., 4:]

            tokenizer_input = tokenizer_input.unsqueeze(1)  # add sequence dimension (B, 1, F)

            # Reconstruct required tokenizer observations only
            tokenizer_obs = {}
            index = 0
            for feature_name in self.required_tokenizer_obs:
                feature_dims = tuple(self.module.tokenizer_obs_dims[feature_name])
                feature_size = torch.prod(torch.tensor(feature_dims)).item()
                feature_data = tokenizer_input[..., index : index + feature_size]
                tokenizer_obs[feature_name] = feature_data.reshape(
                    feature_data.shape[:2] + feature_dims
                )
                index += feature_size

            all_encoded_tokens = []
            for encoder_name in self.encoder_names:
                encoder_input_features = self.module.encoder_input_features[encoder_name]
                encoder_tokenizer_obs = {
                    k: tokenizer_obs[k] for k in encoder_input_features if k in tokenizer_obs
                }
                input_mask_config = self.module.encoder_input_mask_configs.get(encoder_name)
                if input_mask_config is not None:
                    if len(self.encoder_names) != 1:
                        raise ValueError(
                            "Masked encoder ONNX export currently requires exactly one encoder"
                        )
                    encoder_tokenizer_obs[input_mask_config["selector"]] = selector.reshape(
                        selector.shape + (1,)
                    )
                raw_latents = self.module.encode(
                    encoder_name,
                    encoder_tokenizer_obs,
                    no_quantization=True,
                )
                all_encoded_tokens.append(raw_latents)

            if len(self.encoder_names) == 1:
                return all_encoded_tokens[0].flatten(start_dim=-2)

    wrapper = EncodersOnlyWrapper(module, encoder_names, required_tokenizer_obs)

    obs_dict = {
        "actor_obs": torch.cat([example_encoder_index, example_tokenizer_obs], dim=-1),
    }
    example_input_dict = {"obs_dict": obs_dict}

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            example_input_dict,
            full_path,
            verbose=False,
            input_names=["obs_dict"],
            output_names=["encoded_tokens"],
            opset_version=13,
            dynamo=False,
        )

    print(  # noqa: T201
        f"\nExported ENCODERS ONLY ONNX model with {len(encoder_names)} encoders: {encoder_names}"
    )
    print(f"Saved to: {full_path}")  # noqa: T201
    print(f"Required tokenizer observations: {required_tokenizer_obs}")  # noqa: T201
    print(  # noqa: T201
        f"Input shapes: tokenizer_obs={example_tokenizer_obs.shape}, "
        f"selector_prefix={example_encoder_index.shape}, "
        f"single_masked_encoder={single_masked_encoder}"
    )

def _write_onnx_metadata(path, metadata):
    try:
        import onnx
    except ImportError:
        logger.warning("onnx is not installed; skipping metadata write for {}", path)
        return
    model = onnx.load(path)
    existing = {entry.key: entry for entry in model.metadata_props}
    for key, value in metadata.items():
        if key in existing:
            existing[key].value = str(value)
            continue
        entry = onnx.StringStringEntryProto()
        entry.key = str(key)
        entry.value = str(value)
        model.metadata_props.append(entry)
    onnx.save(model, path)

def export_universal_token_decoder_as_onnx(
    universal_token_module, decoder_name, path, exported_model_name, batch_size=1
):
    """Export only the DECODER of a UniversalTokenModule as ONNX.

    Input layout::

        [proprioception(N) | encoded_tokens(64)]

    ``N`` is the width of ``proprioception_features`` for this checkpoint (e.g. 93
    by default, 96 with ``body_lin_acc`` enabled), so the exported input dimension
    follows the trained observation layout automatically.

    Args:
        universal_token_module: The UniversalTokenModule instance.
        decoder_name: Name of the decoder to use.
        path: Directory path to save the ONNX model.
        exported_model_name: Name of the exported ONNX file.
        batch_size: Batch size for example input.
    """
    os.makedirs(path, exist_ok=True)
    full_path = os.path.join(path, exported_model_name)

    module = copy.deepcopy(universal_token_module).to("cpu")
    module.eval()
    decoder = module.decoders[decoder_name]

    if not getattr(decoder, "is_transformer_decoder", False):
        raise ValueError("Expected the causal Transformer decoder")
    if True:
        proprioception_dim = sum(
            module.obs_dim_dict[key]
            for key in module.proprioception_features
            if key in module.obs_dim_dict
        ) or module.obs_dim_dict["actor_obs"]
        token_total_dim = module.token_total_dim
        frame_dim = proprioception_dim + token_total_dim
        if frame_dim != decoder.input_dim:
            raise ValueError(
                f"Transformer frame dimension mismatch: export={frame_dim}, "
                f"decoder={decoder.input_dim}"
            )
        window_size = decoder.window_size
        num_layers = len(decoder.layers)
        num_heads = decoder.layers[0].attn.num_heads
        head_dim = decoder.layers[0].attn.head_dim
        example_input = torch.zeros(batch_size, frame_dim, device="cpu")
        example_past_key_values = torch.zeros(
            num_layers,
            2,
            batch_size,
            num_heads,
            window_size,
            head_dim,
            device="cpu",
        )
        example_cache_valid = torch.zeros(batch_size, window_size, device="cpu")
        example_abs_position = torch.zeros(batch_size, device="cpu")
        output_feature_dims = module.decoder_output_feature_dims[decoder_name]
        output_offsets = {}
        output_offset = 0
        for feature_name, feature_dim in output_feature_dims.items():
            output_offsets[feature_name] = (output_offset, output_offset + feature_dim)
            output_offset += feature_dim
        if "action" not in output_offsets:
            raise ValueError(
                f"Transformer decoder '{decoder_name}' has no deployable action output"
            )
        action_start, action_end = output_offsets["action"]
        class TransformerDecoderOnlyWrapper(nn.Module):
            def __init__(
                self,
                module,
                decoder_name,
                window_size,
                frame_dim,
                proprioception_dim,
                action_slice,
            ):
                super().__init__()
                self.module = module
                self.decoder_name = decoder_name
                self.window_size = window_size
                self.frame_dim = frame_dim
                self.proprioception_dim = proprioception_dim
                self.action_start, self.action_end = action_slice

            def forward(self, obs_dict, past_key_values, cache_valid, abs_position):
                frames = obs_dict["actor_obs"].reshape(-1, self.frame_dim)
                decode_input_dict = {
                    "proprioception": frames[..., : self.proprioception_dim],
                    "token_flattened": frames[..., self.proprioception_dim :],
                }
                input_features = self.module.decoder_input_features[self.decoder_name]
                decoder_input = torch.cat(
                    [decode_input_dict[key] for key in input_features],
                    dim=-1,
                )
                decoder = self.module.decoders[self.decoder_name]
                outputs = decoder.forward_onnx_step(
                    decoder_input,
                    past_key_values=past_key_values,
                    cache_valid=cache_valid,
                    abs_position=abs_position,
                )
                flat_outputs, present_key_values, present_cache_valid, present_abs_position = (
                    outputs
                )
                action = flat_outputs[..., self.action_start : self.action_end]
                return (
                    action,
                    present_key_values,
                    present_cache_valid,
                    present_abs_position,
                )

        wrapper = TransformerDecoderOnlyWrapper(
            module,
            decoder_name,
            window_size,
            frame_dim,
            proprioception_dim,
            (action_start, action_end),
        )
        example_input_dict = {"actor_obs": example_input}
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (
                    example_input_dict,
                    example_past_key_values,
                    example_cache_valid,
                    example_abs_position,
                ),
                full_path,
                verbose=False,
                input_names=[
                    "obs_dict",
                    "past_key_values",
                    "cache_valid",
                    "abs_position",
                ],
                output_names=[
                    "action",
                    "present_key_values",
                    "present_cache_valid",
                    "present_abs_position",
                ],
                opset_version=17,
                dynamo=False,
            )
        rope_max_seq_len = getattr(decoder, "rope_max_seq_len", None)
        metadata = {}
        if rope_max_seq_len is not None:
            metadata["rope_max_seq_len"] = int(rope_max_seq_len)
        if metadata:
            _write_onnx_metadata(full_path, metadata)

        print(  # noqa: T201
            f"\nExported Transformer decoder with KV cache: window={window_size}, "
            f"frame_dim={frame_dim}, input_dim={frame_dim}, "
            f"kv_shape={(num_layers, 2, batch_size, num_heads, window_size, head_dim)}"
        )
        print(f"Saved to: {full_path}")  # noqa: T201
        return
