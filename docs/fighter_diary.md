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


## 9. Verify contact in mjlab

The live viewer started at 2.1 m, outside the reach of these stationary skills. Changed its default to 0.65 m, added a contact-test button, collision geometry and measured force readouts.

Moved the live demo and new training path to mjlab's GPU Simulation. Earlier policy results remain labeled CPU MuJoCo. Identical-command trials with collisions enabled and disabled confirm the response: the GPU kick moved the opponent 12.6 cm with contacts and 1.1 cm without. Punch forces were 43.5 N and 29.2 N; their body displacement is small. The measured kick peaked at 221 N after one second of standing. These are simulator measurements, not calibrated hardware impacts.

The new video shows the actual robot surfaces beside the collision shapes. It demonstrates the controller and physics; it is not evidence that the high-level fighter improved. [Contact report](results/fighter/mjlab-contacts.json).

All four admitted skills passed the mjlab clean and two 40 N disturbance trials. The cold-start qualification also recorded a much larger kick transient (about 1.03 kN); the 221 N figure above applies only to the standing-start contact audit. Contact forces depend on initialization and solver details, and have not been calibrated to a real robot.

Training resumed in mjlab from the earlier mixed punch/kick selector, with active opponents and decision-event samples. Its results will be evaluated separately; the backend change alone is not a learning improvement.


## 10. Check the first mjlab training round

After 128 skill-decision samples, both matches against the cyclic attacker were draws. The transferred starting policy drew once and lost once. Direct matches between the two selectors were also draws. This one-seed, two-side check is diagnostic; it does not establish a stronger fighter. Right punches still dominate the new policy.

The [experimental checkpoints](../fighter/checkpoints/mjlab_128/README.md), complete comparison and recorded physics video are included. The second scheduled round saved a checkpoint at 256 skill decisions. Its later evaluation is recorded below. [Completed run metadata](results/fighter/mjlab-256-run.json).


## 11. Evaluate the 256-decision checkpoint

On seeds 2001–2003 and both sides, the old-geometry checkpoint won five and drew one against random actions, and won two, drew three and lost one against the cyclic attacker. There were no falls. Right punches still dominated. This remains a small diagnostic sample; it does not establish a robust strategy.

## 12. Correct the physical model

Pinned Unitree's mode 15 URDF and CAD. The old body-contact capsules did not describe the surfaces meeting the opponent. Replaced them with conservative convex shells, checked all articulated joint frames, and preserved the controller's inertias and foot support contacts. Added WBC-AGILE's delayed DC motor equations with mode 15 limits and GigaBrain gains. [Exact sources and adaptation](g1_physics.md).

Guard, both punches and the right kick passed clean and 40 N disturbance trials. All 16 consecutive skill transitions stayed upright in mjlab. The punches now miss at 0.65 m. At 0.55 m, the right punch reaches the actual head shell, so the new boxing profile explicitly counts head and body targets. Historical scores retain their old rules.

With corrected shells and one second of settling, the kick displaced the opponent 18.3 cm with contact and 1.1 cm without; its peak force was 557 N. Punch peaks were 111 N and 82 N. Maximum penetration in that kick trial was 13.4 mm. These are uncalibrated solver measurements, not hardware impact predictions. [Contact report](results/fighter/mode15-agile-contacts.json).

## 13. Change collection and opponents

Integrated the actual PufferLib 3 PuffeRL learner, retaining physical mjlab workers and frozen GigaBrain controllers. Skill-decision samples avoid learning repeatedly from forced holds. Opponents include random actions, three fixed strike specialists and immutable past checkpoints, weighted toward recent losses. This is PFSP-style sampling, not a full game-theoretic league. Evaluation compares saved actors with the unchanged starting actor under the new geometry and rules.


## 14. Evaluate the completed PuffeRL run

Four updates collected 1,024 new skill decisions and completed 118 training matches in about 24 minutes. On six paired evaluation matches per opponent, the most-likely policy finished 2 wins / 3 draws / 1 loss against the cyclic attacker and 0 / 2 / 4 against random actions. The transferred baseline was 2 / 1 / 3 and 0 / 3 / 3 respectively. All remained upright. It still chose 42 right punches and 6 kicks per opponent. These mixed results do not establish a stronger fighter.

The [portable run](../fighter/checkpoints/agile_1024/README.md) includes the starting actor, four snapshots, original opponent anchors, native weights and Adam state. A continuation check restored identical starting weights, advanced Adam from step 16 to 17, completed eight new decisions and exited normally. The original process saved every checkpoint and its completion record before exiting 143. The cause of the final signal was not established; the current implementation uses graceful worker shutdown and passed the continuation check.


## 15. Check sampling separately

On seeds 4001–4003 and both sides, sampling the starting actor produced 4 wins / 1 draw / 1 loss against the cyclic attacker. The final actor produced 3 / 0 / 3. Random-opponent outcomes changed from 2 / 3 / 1 to 3 / 1 / 2, while mean return decreased against both opponents. All matches remained upright. More left punches and kicks did not establish better tactics.

Keep the transferred baseline as the reference, with both recordings and the regression preserved. The next curriculum needs qualified approach and recovery transitions: the current stationary library cannot deliberately close a gap. These small development samples and uncalibrated simulation do not establish real-robot fighting performance.

The extra starting-actor evaluation also saved all eight matches and its combined report before exit 143. The merged report verifies all three seeds, both sides and complete 30-second matches; it retains this process-status caveat.
