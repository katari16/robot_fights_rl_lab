import inspect
import torch.nn as nn

class BaseModule(nn.Module):
    """MLP with optional temporal input/output dimensions."""

    def __init__(
        self,
        obs_dim_dict=None,
        module_config_dict=None,
        module_dim_dict={},
        env_config=None,
        algo_config=None,
        process_output_dim=False,
        input_dim=None,
        output_dim=None,
        num_input_temporal_dims=None,
        num_output_temporal_dims=None,
    ):
        super().__init__()

        self.env_config = env_config
        self.algo_config = algo_config
        if obs_dim_dict is None:
            if env_config is not None:
                self.obs_dim_dict = env_config.robot.algo_obs_dim_dict
        else:
            self.obs_dim_dict = obs_dim_dict

        self.module_config_dict = module_config_dict
        if process_output_dim:
            self.module_config_dict = self._process_module_config(
                self.module_config_dict, self.env_config.robot.actions_dim
            )

        self.module_dim_dict = module_dim_dict

        if input_dim is None:
            self._calculate_input_dim()
        else:
            self.input_dim = input_dim
        if output_dim is None:
            self._calculate_output_dim()
        else:
            self.output_dim = output_dim
        self.num_input_temporal_dims = num_input_temporal_dims
        self.num_output_temporal_dims = num_output_temporal_dims
        if num_input_temporal_dims is not None:
            self.input_dim *= num_input_temporal_dims
        if num_output_temporal_dims is not None:
            self.output_dim *= num_output_temporal_dims

        self._build_network_layer(self.module_config_dict.layer_config)

    def _process_module_config(self, module_config_dict, num_actions):
        """Replace ``"robot_action_dim"`` sentinels with the actual action count.

        Args:
            module_config_dict: Module config containing an ``output_dim`` list.
            num_actions: Number of robot action dimensions to substitute.

        Returns:
            The mutated ``module_config_dict`` with sentinels replaced.
        """
        output_dim_list = module_config_dict["output_dim"]
        if isinstance(output_dim_list, int):
            output_dim_list = [output_dim_list]

        for idx, output_dim in enumerate(output_dim_list):
            if output_dim == "robot_action_dim":
                module_config_dict["output_dim"][idx] = num_actions
        return module_config_dict

    def _calculate_input_dim(self):
        """Calculate total input dimension by summing over ``module_config_dict["input_dim"]``.

        Each entry is resolved as an observation name (looked up in
        ``obs_dim_dict``), a numeric literal, or a named module output
        (looked up in ``module_dim_dict``). Sets ``self.input_dim``.
        """
        # calculate input dimension based on the input specifications
        input_dim = 0
        for each_input in self.module_config_dict["input_dim"]:
            if each_input in self.obs_dim_dict:
                # atomic observation type
                input_dim += self.obs_dim_dict[each_input]
            elif isinstance(each_input, int | float):
                # direct numeric input
                input_dim += each_input
            elif each_input in self.module_dim_dict:
                input_dim += self.module_dim_dict[each_input]
            else:
                current_function_name = inspect.currentframe().f_code.co_name
                raise ValueError(f"{current_function_name} - Unknown input type: {each_input}")

        self.input_dim = input_dim

    def _calculate_output_dim(self):
        """Calculate total output dimension by summing over ``module_config_dict["output_dim"]``.

        Each entry is resolved as a numeric literal or a named module output.
        Sets ``self.output_dim``.
        """
        output_dim = 0
        output_dim_list = self.module_config_dict["output_dim"]
        if isinstance(output_dim_list, int) or isinstance(output_dim_list, str):
            output_dim_list = [output_dim_list]

        for each_output in output_dim_list:
            if isinstance(each_output, int | float):
                output_dim += each_output
            elif each_output in self.module_dim_dict:
                output_dim += self.module_dim_dict[each_output]
            else:
                current_function_name = inspect.currentframe().f_code.co_name
                raise ValueError(f"{current_function_name} - Unknown output type: {each_output}")

        self.output_dim = output_dim

    def _build_mlp_layer(self, layer_config):
        """Build a plain MLP with configurable hidden dims and activation.

        Architecture: ``input -> [hidden_i -> Act]* -> output``. No residual
        connections or normalization.

        Args:
            layer_config: Dict with ``"hidden_dims"`` (list of ints) and
                ``"activation"`` (nn.Module class name).
        """
        layers = []
        hidden_dims = layer_config["hidden_dims"]
        output_dim = self.output_dim
        activation = getattr(nn, layer_config["activation"])()

        layers.append(nn.Linear(self.input_dim, hidden_dims[0]))
        layers.append(activation)

        for l in range(len(hidden_dims)):
            if l == len(hidden_dims) - 1:
                layers.append(nn.Linear(hidden_dims[l], output_dim))
            else:
                layers.append(nn.Linear(hidden_dims[l], hidden_dims[l + 1]))
                layers.append(activation)

        self.module = nn.Sequential(*layers)

    def forward(self, input, **kwargs):
        """Forward pass with automatic temporal dim handling.

        Accepts either a tensor or a dict keyed by observation name. When
        ``num_input_temporal_dims`` is set, flattens the last two dims before
        the network. When ``num_output_temporal_dims`` is set, reshapes the
        output to ``(*, num_output_temporal_dims, feature_per_step)``.

        Args:
            input: Tensor of shape ``(batch, input_dim)`` or
                ``(batch, temporal, feature)``, or a dict mapping observation
                names to tensors (first key in ``input_dim`` config is used).
            **kwargs: Passed through (unused by base; allows subclass compat).

        Returns:
            Output tensor of shape ``(batch, output_dim)`` or
            ``(batch, num_output_temporal_dims, feature_per_step)``.
        """
        if isinstance(input, dict):
            input_obs_key = self.module_config_dict["input_dim"][0]
            input = input[input_obs_key]
        if self.num_input_temporal_dims is not None:
            input = input.view(*input.shape[:-2], self.input_dim)
        output = self.module(input)
        if self.num_output_temporal_dims is not None:
            output = output.view(
                *output.shape[:-1],
                self.num_output_temporal_dims,
                self.output_dim // self.num_output_temporal_dims,
            )
        return output

    def _build_network_layer(self, layer_config):
        if layer_config["type"] != "MLP":
            raise ValueError("Only MLP layers are supported")
        self._build_mlp_layer(layer_config)
