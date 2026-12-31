"""Package an existing actor for complete-controller sagittal reflection.

No network weights are optimized or mathematically modified. The runtime flag
requests reflection of measured inputs and joint targets around that actor.
"""

import argparse
import copy
import hashlib
from pathlib import Path
import torch
from run import RELEASE, RELEASE_SHA256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=RELEASE)
    p.add_argument('--role',choices=['ego','opponent'],default='opponent')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    digest=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if args.checkpoint.resolve()==RELEASE and digest!=RELEASE_SHA256:
        raise ValueError('Released checkpoint changed')
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if 'option_policy' in checkpoint or checkpoint.get('mirrored'):
        raise ValueError('Provide an unreflected flat actor')
    if args.role=='opponent':
        state=checkpoint['model_state_dict']
        for name,value in list(state.items()):
            if name.startswith(('taskpolicy_opponent.','critic_opponent.')) or name=='std_opponent':
                state[name.replace('opponent','ego',1)]=value.clone()
        for prefix in ('taskpolicy_obs_normalizer','privileged_obs_normalizer','optimizer'):
            checkpoint[prefix+'_ego_state_dict']=copy.deepcopy(checkpoint[prefix+'_opponent_state_dict'])
    checkpoint.pop('avg_model_state_dict',None)
    checkpoint.pop('avg_model_state_dict_opponent',None)
    checkpoint['mirrored']=True
    checkpoint['reflection_source']={'sha256':digest,'role':args.role,'method':'Complete raw observation and target reflection in symmetry.py; network parameters unchanged'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save(checkpoint,args.output)
    print(args.output)


if __name__=='__main__':main()
