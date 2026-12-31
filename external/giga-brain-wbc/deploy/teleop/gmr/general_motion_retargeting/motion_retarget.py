"""General Motion Retargeting (GMR) solver.

Vendored from YanjieZe/GMR (MIT). This copy tracks the upstream module and
adds the PICO (``xrobot``) to Maker L01 retargeting path plus the small set of
solver features that path needs: posture regularization, fixed iteration
counts, and independent root horizontal scaling. Everything else keeps the
upstream behaviour so ``unitree_g1`` retargeting is unchanged.
"""

import json

import mink
import mujoco as mj
import numpy as np
from rich import print
from scipy.spatial.transform import Rotation as R

from .params import IK_CONFIG_DICT, ROBOT_XML_DICT


class GeneralMotionRetargeting:
    """General Motion Retargeting (GMR).
    """
    def __init__(
        self,
        src_human: str | None = None,
        tgt_robot: str | None = None,
        actual_human_height: float = None,
        solver: str="daqp", # change from "quadprog" to "daqp".
        damping: float=5e-1, # change from 1e-1 to 1e-2.
        verbose: bool=True,
        use_velocity_limit: bool=False,
        *,
        robot_xml: str | None = None,
        ik_config_path: str | None = None,
    ) -> None:
        """Create a retargeter.

        ``src_human``/``tgt_robot`` select a registered robot and IK config
        from :mod:`.params`, matching the upstream GMR API. Callers that keep
        their own robot resources can pass ``robot_xml``/``ik_config_path``
        instead.
        """
        if robot_xml is None:
            if tgt_robot is None:
                raise ValueError(
                    "tgt_robot is required when robot_xml is not provided"
                )
            robot_xml = ROBOT_XML_DICT[tgt_robot]
        if ik_config_path is None:
            if src_human is None or tgt_robot is None:
                raise ValueError(
                    "src_human and tgt_robot are required when ik_config_path "
                    "is not provided"
                )
            ik_config_path = IK_CONFIG_DICT[src_human][tgt_robot]

        self.src_human = src_human
        self.tgt_robot = tgt_robot

        # load the robot model
        self.xml_file = str(robot_xml)
        if verbose:
            print("Use robot model: ", self.xml_file)
        self.model = mj.MjModel.from_xml_path(self.xml_file)
        
        # Print DoF names in order
        print("[GMR] Robot Degrees of Freedom (DoF) names and their order:")
        self.robot_dof_names = {}
        for i in range(self.model.nv):  # 'nv' is the number of DoFs
            dof_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_JOINT, self.model.dof_jntid[i])
            self.robot_dof_names[dof_name] = i
            if verbose:
                print(f"DoF {i}: {dof_name}")
            
            
        print("[GMR] Robot Body names and their IDs:")
        self.robot_body_names = {}
        for i in range(self.model.nbody):  # 'nbody' is the number of bodies
            body_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_BODY, i)
            self.robot_body_names[body_name] = i
            if verbose:
                print(f"Body ID {i}: {body_name}")
        
        print("[GMR] Robot Motor (Actuator) names and their IDs:")
        self.robot_motor_names = {}
        for i in range(self.model.nu):  # 'nu' is the number of actuators (motors)
            motor_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_ACTUATOR, i)
            self.robot_motor_names[motor_name] = i
            if verbose:
                print(f"Motor ID {i}: {motor_name}")

        # Load the IK config
        with open(IK_CONFIG_DICT[src_human][tgt_robot]) as f:
            ik_config = json.load(f)
        if verbose:
            print("Use IK config: ", IK_CONFIG_DICT[src_human][tgt_robot])
        
        # compute the scale ratio based on given human height and the assumption in the IK config
        if actual_human_height is not None:
            ratio = actual_human_height / ik_config["human_height_assumption"]
        else:
            ratio = 1.0
            
        # adjust the human scale table
        for key in ik_config["human_scale_table"].keys():
            ik_config["human_scale_table"][key] = ik_config["human_scale_table"][key] * ratio
    

        # used for retargeting
        self.ik_match_table1 = ik_config["ik_match_table1"]
        self.ik_match_table2 = ik_config["ik_match_table2"]
        self.human_root_name = ik_config["human_root_name"]
        self.robot_root_name = ik_config["robot_root_name"]
        self.use_ik_match_table1 = ik_config["use_ik_match_table1"]
        self.use_ik_match_table2 = ik_config["use_ik_match_table2"]
        self.human_scale_table = ik_config["human_scale_table"]
        self.ground = ik_config["ground_height"] * np.array([0, 0, 1])
        self.joint_posture_costs = ik_config.get("joint_posture_costs", {})
        self.joint_posture_targets_rad = ik_config.get("joint_posture_targets_rad", {})
        self.joint_posture_stage = ik_config.get("joint_posture_stage", "both")
        self.adaptive_task_weights = ik_config.get("adaptive_task_weights")
        self.adaptive_standing_state = None
        self.solver_iterations = ik_config.get("solver_iterations")
        if self.solver_iterations is not None and self.solver_iterations < 1:
            raise ValueError("solver_iterations must be at least 1")
        self.solver_warmup_frames = int(ik_config.get("solver_warmup_frames", 0))
        self.solver_warmup_iterations = int(
            ik_config.get("solver_warmup_iterations", self.solver_iterations or 1)
        )
        if self.solver_warmup_frames < 0 or self.solver_warmup_iterations < 1:
            raise ValueError(
                "solver_warmup_frames must be non-negative and "
                "solver_warmup_iterations must be at least 1"
            )
        self.retarget_count = 0
        
        # Root horizontal scale: controls XY displacement scaling independently from
        # the pelvis height scale. Default 1.0 means horizontal displacement is not 
        # scaled down, which prevents foot sliding when the robot is shorter than human.
        # Can be overridden in IK config via "root_horizontal_scale".
        explicit_horizontal_scale = ik_config.get("root_horizontal_scale")
        if explicit_horizontal_scale is None:
            # Keep the upstream all-axis root scaling when the IK config does
            # not opt into independent horizontal scaling. The scale table has
            # already been multiplied by the human height ratio above.
            self.root_horizontal_scale = self.human_scale_table[self.human_root_name]
        else:
            self.root_horizontal_scale = float(explicit_horizontal_scale)
            if actual_human_height is not None:
                self.root_horizontal_scale *= ratio

        self.max_iter = 10

        self.solver = solver
        self.damping = damping

        self.human_body_to_task1 = {}
        self.human_body_to_task2 = {}
        self.pos_offsets1 = {}
        self.rot_offsets1 = {}
        self.pos_offsets2 = {}
        self.rot_offsets2 = {}

        self.task_errors1 = {}
        self.task_errors2 = {}

        self.ik_limits = [mink.ConfigurationLimit(self.model)]
        if use_velocity_limit:
            velocity_limits = {}
            for joint_id in range(self.model.njnt):
                joint_type = self.model.jnt_type[joint_id]
                if joint_type == mj.mjtJoint.mjJNT_FREE:
                    continue
                joint_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_JOINT, joint_id)
                dof_count = 3 if joint_type == mj.mjtJoint.mjJNT_BALL else 1
                velocity_limits[joint_name] = np.full(dof_count, 3 * np.pi)
            self.ik_limits.append(mink.VelocityLimit(self.model, velocity_limits))
            
        self.setup_retarget_configuration()
        
        self.ground_offset = 0.0

    def setup_retarget_configuration(self):
        self.configuration = mink.Configuration(self.model)
    
        self.tasks1 = []
        self.tasks2 = []
        
        for frame_name, entry in self.ik_match_table1.items():
            body_name, pos_weight, rot_weight, pos_offset, rot_offset = entry
            if pos_weight != 0 or rot_weight != 0:
                task = mink.FrameTask(
                    frame_name=frame_name,
                    frame_type="body",
                    position_cost=pos_weight,
                    orientation_cost=rot_weight,
                    lm_damping=1,
                )
                self.human_body_to_task1[body_name] = task
                self.pos_offsets1[body_name] = np.array(pos_offset) - self.ground
                self.rot_offsets1[body_name] = R.from_quat(
                    rot_offset, scalar_first=True
                )
                self.tasks1.append(task)
                self.task_errors1[task] = []
        
        for frame_name, entry in self.ik_match_table2.items():
            body_name, pos_weight, rot_weight, pos_offset, rot_offset = entry
            if pos_weight != 0 or rot_weight != 0:
                task = mink.FrameTask(
                    frame_name=frame_name,
                    frame_type="body",
                    position_cost=pos_weight,
                    orientation_cost=rot_weight,
                    lm_damping=1,
                )
                self.human_body_to_task2[body_name] = task
                self.pos_offsets2[body_name] = np.array(pos_offset) - self.ground
                self.rot_offsets2[body_name] = R.from_quat(
                    rot_offset, scalar_first=True
                )
                self.tasks2.append(task)
                self.task_errors2[task] = []

        if self.joint_posture_costs:
            posture_cost = np.zeros(self.model.nv)
            posture_target = self.model.qpos0.copy()
            for joint_name, cost in self.joint_posture_costs.items():
                joint_id = self.model.joint(joint_name).id
                joint_type = self.model.jnt_type[joint_id]
                if joint_type != mj.mjtJoint.mjJNT_HINGE:
                    raise ValueError(
                        "Posture regularization currently supports hinge joints; "
                        f"{joint_name} is not a hinge joint."
                    )
                posture_cost[self.model.jnt_dofadr[joint_id]] = float(cost)
                posture_target[self.model.jnt_qposadr[joint_id]] = float(
                    self.joint_posture_targets_rad.get(
                        joint_name, self.model.qpos0[self.model.jnt_qposadr[joint_id]]
                    )
                )

            self.posture_task = mink.PostureTask(
                self.model, cost=posture_cost, gain=1.0, lm_damping=0.1
            )
            self.posture_task.set_target(posture_target)
            if self.joint_posture_stage in ("first", "both"):
                self.tasks1.append(self.posture_task)
            if self.joint_posture_stage in ("second", "both"):
                self.tasks2.append(self.posture_task)
            if self.joint_posture_stage not in ("first", "second", "both"):
                raise ValueError(
                    "joint_posture_stage must be 'first', 'second', or 'both'; "
                    f"got {self.joint_posture_stage!r}"
                )

  
    def update_targets(self, human_data, offset_to_ground=False, ground_clearance=0.1):
        # scale human data in local frame
        human_data = self.to_numpy(human_data)
        self.update_adaptive_task_weights(human_data)
        scaled_human_data = self.scale_human_data(
            human_data, self.human_root_name, self.human_scale_table
        )
        human_data1 = self.offset_human_data(
            scaled_human_data, self.pos_offsets1, self.rot_offsets1
        )
        human_data2 = self.offset_human_data(
            scaled_human_data, self.pos_offsets2, self.rot_offsets2
        )
        human_data1 = self.apply_ground_offset(human_data1)
        human_data2 = self.apply_ground_offset(human_data2)
        if offset_to_ground:
            human_data1 = self.offset_human_data_to_ground(human_data1, ground_clearance)
            human_data2 = self.offset_human_data_to_ground(human_data2, ground_clearance)
        self.scaled_human_data = human_data1

        if self.use_ik_match_table1:
            for body_name in self.human_body_to_task1.keys():
                task = self.human_body_to_task1[body_name]
                pos, rot = human_data1[body_name]
                task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(rot), pos))

        if self.use_ik_match_table2:
            for body_name in self.human_body_to_task2.keys():
                task = self.human_body_to_task2[body_name]
                pos, rot = human_data2[body_name]
                task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(rot), pos))

    def update_adaptive_task_weights(self, human_data):
        """Blend standing and dynamic IK weights from the source knee flexion."""
        config = self.adaptive_task_weights
        if not config:
            return

        def knee_flexion(side):
            upper = human_data[f"{side}UpLeg"][0]
            knee = human_data[f"{side}Leg"][0]
            foot = human_data[f"{side}Foot"][0]
            thigh = upper - knee
            shin = foot - knee
            cosine = np.dot(thigh, shin) / (
                np.linalg.norm(thigh) * np.linalg.norm(shin)
            )
            return np.pi - np.arccos(np.clip(cosine, -1.0, 1.0))

        max_knee_flexion = max(knee_flexion("Left"), knee_flexion("Right"))
        straight_angle = float(config["straight_knee_angle_rad"])
        bent_angle = float(config["bent_knee_angle_rad"])
        if bent_angle <= straight_angle:
            raise ValueError("bent_knee_angle_rad must exceed straight_knee_angle_rad")
        raw_standing = np.clip(
            (bent_angle - max_knee_flexion) / (bent_angle - straight_angle),
            0.0,
            1.0,
        )

        sample_fps = float(config["sample_fps"])
        time_constant_s = float(config["time_constant_s"])
        if sample_fps <= 0.0 or time_constant_s <= 0.0:
            raise ValueError("adaptive weight sample_fps and time_constant_s must be positive")
        alpha = 1.0 - np.exp(-1.0 / (sample_fps * time_constant_s))
        if self.adaptive_standing_state is None:
            self.adaptive_standing_state = raw_standing
        else:
            self.adaptive_standing_state += alpha * (
                raw_standing - self.adaptive_standing_state
            )

        def blend(name):
            dynamic_cost, standing_cost = config[name]
            return dynamic_cost + self.adaptive_standing_state * (
                standing_cost - dynamic_cost
            )

        self.human_body_to_task2["Hips"].cost[3:] = blend(
            "pelvis_orientation_cost"
        )
        knee_cost = blend("knee_posture_cost")
        for joint_name in tuple(
            config.get("knee_joints", ("l_knee_y_joint", "r_knee_y_joint"))
        ):
            joint_id = self.model.joint(joint_name).id
            self.posture_task.cost[self.model.jnt_dofadr[joint_id]] = knee_cost
        leg_orientation_cost = blend("leg_orientation_cost")
        for body_name in ("LeftUpLeg", "LeftLeg", "RightUpLeg", "RightLeg"):
            self.human_body_to_task2[body_name].cost[3:] = leg_orientation_cost
            
            
    def retarget(self, human_data, offset_to_ground=False, ground_clearance=0.1):
        # Update the task targets
        self.update_targets(human_data, offset_to_ground, ground_clearance)
        fixed_iterations = self.solver_iterations
        if fixed_iterations is not None and self.retarget_count < self.solver_warmup_frames:
            fixed_iterations = self.solver_warmup_iterations

        if self.use_ik_match_table1:
            self.solve_task_stack(self.tasks1, self.error1, fixed_iterations)

        if self.use_ik_match_table2:
            self.solve_task_stack(self.tasks2, self.error2, fixed_iterations)
                
        self.retarget_count += 1
        return self.configuration.data.qpos.copy()

    def solve_task_stack(self, tasks, error_fn, fixed_iterations):
        """Solve one IK stage with either fixed or convergence-based iterations."""
        dt = self.configuration.model.opt.timestep
        if fixed_iterations is not None:
            for _ in range(fixed_iterations):
                velocity = mink.solve_ik(
                    self.configuration,
                    tasks,
                    dt,
                    self.solver,
                    self.damping,
                    self.ik_limits,
                )
                self.configuration.integrate_inplace(velocity, dt)
            return

        curr_error = error_fn()
        velocity = mink.solve_ik(
            self.configuration, tasks, dt, self.solver, self.damping, self.ik_limits
        )
        self.configuration.integrate_inplace(velocity, dt)
        next_error = error_fn()
        num_iter = 0
        while curr_error - next_error > 0.001 and num_iter < self.max_iter:
            curr_error = next_error
            velocity = mink.solve_ik(
                self.configuration, tasks, dt, self.solver, self.damping, self.ik_limits
            )
            self.configuration.integrate_inplace(velocity, dt)
            next_error = error_fn()
            num_iter += 1


    def error1(self):
        return np.linalg.norm(
            np.concatenate(
                [task.compute_error(self.configuration) for task in self.tasks1]
            )
        )
    
    def error2(self):
        return np.linalg.norm(
            np.concatenate(
                [task.compute_error(self.configuration) for task in self.tasks2]
            )
        )


    def to_numpy(self, human_data):
        return {
            body_name: [np.asarray(pose[0]), np.asarray(pose[1])]
            for body_name, pose in human_data.items()
        }


    def scale_human_data(self, human_data, human_root_name, human_scale_table):
        
        human_data_local = {}
        root_pos, root_quat = human_data[human_root_name]
        
        # scale root position
        # The pelvis scale is designed for height matching (vertical axis),
        # but applying the same scale to horizontal displacement causes foot sliding
        # when the robot is shorter than the human, because the root moves slower
        # while the legs still animate at full stride.
        # Solution: use root_horizontal_scale (default 1.0) for XY, pelvis scale for Z.
        root_scale = human_scale_table[human_root_name]
        horizontal_scale = self.root_horizontal_scale
        scaled_root_pos = root_pos.copy()
        scaled_root_pos[0] *= horizontal_scale  # X
        scaled_root_pos[1] *= horizontal_scale  # Y
        scaled_root_pos[2] *= root_scale         # Z (height)
        
        # scale other body parts in local frame
        for body_name in human_data.keys():
            if body_name not in human_scale_table:
                continue
            if body_name == human_root_name:
                continue
            else:
                # transform to local frame (only position)
                human_data_local[body_name] = (human_data[body_name][0] - root_pos) * human_scale_table[body_name]
            
        # transform the human data back to the global frame
        human_data_global = {human_root_name: (scaled_root_pos, root_quat)}
        for body_name in human_data_local.keys():
            human_data_global[body_name] = (human_data_local[body_name] + scaled_root_pos, human_data[body_name][1])

        return human_data_global
    
    def offset_human_data(self, human_data, pos_offsets, rot_offsets):
        """the pos offsets are applied in the local frame"""
        offset_human_data = {}
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            offset_human_data[body_name] = [pos, quat]
            # apply rotation offset first
            updated_quat = (R.from_quat(quat, scalar_first=True) * rot_offsets[body_name]).as_quat(scalar_first=True)
            offset_human_data[body_name][1] = updated_quat
            
            local_offset = pos_offsets[body_name]
            # compute the global position offset using the updated rotation
            global_pos_offset = R.from_quat(updated_quat, scalar_first=True).apply(local_offset)
            
            offset_human_data[body_name][0] = pos + global_pos_offset
           
        return offset_human_data
            
    def offset_human_data_to_ground(self, human_data, ground_offset=0.1):
        """find the lowest point of the human data and offset the human data to the ground"""
        offset_human_data = {}
        lowest_pos = np.inf

        for body_name in human_data.keys():
            # only consider the foot/Foot
            if "Foot" not in body_name and "foot" not in body_name:
                continue
            pos, quat = human_data[body_name]
            if pos[2] < lowest_pos:
                lowest_pos = pos[2]
                lowest_body_name = body_name
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            offset_human_data[body_name] = [pos, quat]
            offset_human_data[body_name][0] = pos - np.array([0, 0, lowest_pos]) + np.array([0, 0, ground_offset])
        return offset_human_data

    def set_ground_offset(self, ground_offset):
        self.ground_offset = ground_offset

    def apply_ground_offset(self, human_data):
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            human_data[body_name][0] = pos - np.array([0, 0, self.ground_offset])
        return human_data
