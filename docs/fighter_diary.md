# Fighter experiment diary

[Architecture and commands](fighter.md) · [Research](fighter_research.md)

Each entry records a measured result and the decision it led to. Simulation success is not hardware qualification.

## 1. Reproduce the controller

Loaded the released GigaBrain G1 ONNX encoder and decoder. Two independent controller histories kept both G1s standing for 10 simulated seconds, without a harness or state resets. This established the observation, joint-order and timing contract before changing the motions.

## 2. Check what the generated motions actually do

Kimodo generated the first candidates from five pose constraints. Balance tests passed, but the step motions barely moved and the initial punches went too high. G1's elbow zero represents a bent arm. Corrected that convention, removed ineffective steps from the action library, and added measured reach checks.

## 3. Test contact before training

The revised five-skill library passed all 25 pairwise transitions in air. At 0.55–0.75 m separation, none of its 12 strike trials scored a torso or pelvis contact. The limbs passed beside the scoring targets. A selector would have had little useful reward to learn from.

Added inverse-kinematics targets at the actual hand and foot collision surfaces, then regenerated candidates with Kimodo. Admission now requires a stable scoring contact as well as clean and disturbance trials. This avoids spending training time on an ineffective action set.

## 4. Admit a usable action set

Soft pose constraints still missed the target after conversion to G1 joints. Added smooth corrections through the sparse poses, then tested the resulting trajectories in physics. Guard, both punches and right kick passed; left kick did not. The referee counts feet and shins for kicks, hands for punches, and only torso/pelvis targets. This rule was fixed before selector training. All 16 admitted skill transitions stayed upright in the ungloved model.

## 5. Preserve the baseline and the regression

The untrained deterministic selector happened to favor right kicks. On six development matches per opponent it won 6 against standing, 4 against random and 1 against the cyclic attacker. At 4,096 steps those outcomes were unchanged. At 8,192 steps it chose right punches throughout: standing points rose, but it lost all six cyclic-attacker matches. Higher training return did not establish a stronger fighter.

The first process was interrupted after its last 8,192-step checkpoint; no later checkpoint is claimed. The next run resumes that saved policy, fixes the finite match clock's terminal handling, extends reward credit through long skills and retains historical opponents from the start.

## 6. Fit the boxing gloves

Fetched the published HoloBoxing URDF and glove meshes. Applied only the end-effector geometry to the existing mode-15 controller model, keeping body dynamics and actuators identical. Collision meshes have 156 triangles each. Old evaluations remain labeled ungloved; qualification and training for the boxing variant are separate.

[Open the HTML diary with videos](experiments/fighter/index.html).


## 7. Check the corrected continuation

At 16,384 cumulative fixed-rate training steps, the policy mixed punches and kicks. Against the cyclic attacker, the development result changed from 0 wins / 0 draws / 6 losses to 2 / 4 / 0. Random-opponent results recovered to 4 / 1 / 1. This is a useful diagnostic improvement, not a large-sample performance claim. Several training settings changed together.

## 8. Spend updates on actual choices

Most fixed-rate samples contain a forced hold while a skill finishes. Added a decision-event collector that advances the opponent and physics normally, then returns when the agent can choose again. A paired test confirms identical physical states and undiscounted match returns. Its sample counts are not directly comparable to fixed-rate steps; physical control ticks are recorded separately.
