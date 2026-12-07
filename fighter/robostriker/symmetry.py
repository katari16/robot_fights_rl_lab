"""Reflect the complete feedback controller across the robot's sagittal plane.

This swaps left/right links, reflects polar vectors and reverses the appropriate
angular/joint axes. Defaults and action scales are included in affine maps;
normalized observations must never be reflected directly.
"""

import torch

CRITIC_BODIES = ['pelvis','left_hip_roll_link','left_knee_link','left_ankle_roll_link',
                'right_hip_roll_link','right_knee_link','right_ankle_roll_link','torso_link',
                'left_shoulder_roll_link','left_elbow_link','left_wrist_yaw_link',
                'right_shoulder_roll_link','right_elbow_link','right_wrist_yaw_link']


def counterpart(name):
    if name.startswith('left_'):
        return 'right_'+name[5:]
    if name.startswith('right_'):
        return 'left_'+name[6:]
    return name


class Reflection:
    def __init__(self, joints, bodies, default, action_offset, action_scale):
        device=default.device
        self.joints=torch.tensor([joints.index(counterpart(x)) for x in joints], device=device)
        self.bodies=torch.tensor([bodies.index(counterpart(x)) for x in bodies], device=device)
        self.critic_bodies=torch.tensor([CRITIC_BODIES.index(counterpart(x)) for x in CRITIC_BODIES],device=device)
        self.sign=torch.tensor([-1. if ('roll' in x or 'yaw' in x) else 1. for x in joints],device=device)
        self.polar=torch.tensor([1.,-1.,1.],device=device)
        self.axial=-self.polar
        self.default=default
        self.offset=torch.broadcast_to(action_offset,default.shape)
        self.scale=torch.broadcast_to(action_scale,default.shape)
        if (self.scale==0).any():
            raise ValueError('Reflection needs nonzero joint action scales')

    @classmethod
    def from_env(cls, env, agent):
        robot=env.scene[agent]
        term=env.action_managers[agent].get_term('joint_pos')
        return cls(robot.joint_names,robot.body_names,robot.data.default_joint_pos,term._offset,term._scale)

    def parameters(self, ids, ndim):
        values=[x if ids is None else x[ids] for x in (self.default,self.offset,self.scale)]
        while values[0].ndim < ndim:
            values=[x.unsqueeze(-2) for x in values]
        return values

    def action(self, action, ids=None):
        _,offset,scale=self.parameters(ids,action.ndim)
        target=offset+scale*action
        return (target[...,self.joints]*self.sign-offset)/scale

    def proprioception(self, obs, ids=None):
        if obs.shape[-1]!=90:
            raise ValueError('Expected 90 proprioceptive values')
        default,_,_=self.parameters(ids,obs.ndim)
        q=(obs[...,3:32]+default)[...,self.joints]*self.sign-default
        v=obs[...,32:61][...,self.joints]*self.sign
        a=self.action(obs[...,61:90],ids)
        return torch.cat((obs[...,:3]*self.axial,q,v,a),-1)

    def hand_vectors(self, x):
        shape=x.shape
        return (x.reshape(*shape[:-1],2,3)[...,[1,0],:]*self.polar).reshape(shape)

    def task(self, obs, ids=None):
        if obs.shape[-1]!=192:
            raise ValueError('Expected the released 192-value task observation')
        bodies=obs[...,90:180].reshape(*obs.shape[:-1],30,3)[...,self.bodies,:]*self.polar
        return torch.cat((self.proprioception(obs[...,:90],ids),bodies.flatten(-2),
                          self.hand_vectors(obs[...,180:186]),self.hand_vectors(obs[...,186:192])),-1)

    def critic(self, obs, ids=None):
        if obs.shape[-1]!=225:
            raise ValueError('Expected the released 225-value privileged observation')
        pos=obs[...,:42].reshape(*obs.shape[:-1],14,3)[...,self.critic_bodies,:]*self.polar
        ori=obs[...,42:126].reshape(*obs.shape[:-1],14,3,2)[...,self.critic_bodies,:,:]
        ori=ori*self.polar[...,None]*self.polar[:2]
        return torch.cat((pos.flatten(-2),ori.flatten(-3),obs[...,126:129]*self.polar,
                          self.proprioception(obs[...,129:219],ids),self.hand_vectors(obs[...,219:225])),-1)

    def observation(self, obs, ids=None):
        return dict(task_policy=self.task(obs['task_policy'],ids),
                    decoder=self.proprioception(obs['decoder'],ids),
                    prior=self.proprioception(obs['prior'],ids),
                    **({'critic':self.critic(obs['critic'],ids)} if 'critic' in obs else {}))


def skill_action(runner, actor, normalizer, obs, reflection, ids=None):
    """Run an ordinary or option actor with correct physical-side memory."""
    if hasattr(actor,'experts'):
        choices=actor.select(normalizer(obs['task_policy']))
        return bank_action(runner,actor.experts,choices,normalizer,obs,reflection,ids)
    mirrored=getattr(actor,'mirrored',False)
    virtual=reflection.observation(obs,ids) if mirrored else obs
    latent=actor(normalizer(virtual['task_policy']))
    policy=runner.alg.policy
    n=len(latent)
    prior,_=policy.act_inference_prior(runner.prior_obs_normalizer(virtual['prior'].reshape(n,-1)))
    action=policy.decoder(torch.cat((runner.decoder_obs_normalizer(virtual['decoder']),torch.nn.functional.normalize(latent+prior,dim=-1)),-1))
    return reflection.action(action,ids) if mirrored else action


def bank_action(runner, experts, choices, normalizer, obs, reflection, ids=None):
    # The unreflected bank retains the efficient shared-prior path.
    if not any(getattr(x,'mirrored',False) for x in experts):
        from options import choose_latent
        latent=choose_latent(experts,normalizer(obs['task_policy']),choices)
        policy=runner.alg.policy
        prior,_=policy.act_inference_prior(runner.prior_obs_normalizer(obs['prior'].reshape(len(choices),-1)))
        return policy.decoder(torch.cat((runner.decoder_obs_normalizer(obs['decoder']),torch.nn.functional.normalize(latent+prior,dim=-1)),-1))
    action=torch.empty((len(choices),29),device=choices.device)
    for i,expert in enumerate(experts):
        selected=(choices==i).nonzero().flatten()
        if len(selected):
            subset={key:value[selected] for key,value in obs.items()}
            action[selected]=skill_action(runner,expert,normalizer,subset,reflection,selected if ids is None else ids[selected])
    return action


def inference_policy(runner, env):
    reflections={agent:Reflection.from_env(env,agent) for agent in ('robot_A','robot_B')}
    def action(extras):
        return {agent:skill_action(runner,getattr(runner.alg.policy,'taskpolicy_'+role),
                                  getattr(runner,'taskpolicy_obs_normalizer_'+role),
                                  extras['observations'][agent],reflections[agent])
                for agent,role in (('robot_A','ego'),('robot_B','opponent'))}
    return action
