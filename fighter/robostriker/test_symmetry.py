"""Validate complete-controller reflection, including randomized offsets."""

import unittest
import xml.etree.ElementTree as ET
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from run import SOURCE
from symmetry import Reflection, counterpart

URDF=SOURCE/'source/whole_body_tracking/whole_body_tracking/assets/unitree_description/urdf/g1/main.urdf'


@unittest.skipUnless(URDF.exists(),'Run bootstrap to obtain the pinned robot source')
class ReflectionTest(unittest.TestCase):
    def setUp(self):
        self.urdf=ET.parse(URDF).getroot()
        self.joints=[j.get('name') for j in self.urdf.findall('joint') if j.get('type')=='revolute']
        self.bodies=['pelvis']+[j.find('child').get('link') for j in self.urdf.findall('joint') if j.get('type')=='revolute']
        torch.manual_seed(4)
        default=torch.randn(4,29)*.1
        self.reflection=Reflection(self.joints,self.bodies,default,torch.randn(4,29)*.1,torch.rand(4,29)+.2)

    def test_reflection_is_involution_with_asymmetric_offsets_and_scales(self):
        r=self.reflection
        for width,method in ((29,r.action),(90,r.proprioception),(192,r.task),(225,r.critic)):
            x=torch.randn(4,width)
            self.assertTrue(torch.allclose(method(method(x)),x,atol=2e-6),width)
        history=torch.randn(4,10,90)
        self.assertTrue(torch.allclose(r.proprioception(r.proprioception(history)),history,atol=2e-6))
        ids=torch.tensor([1,3])
        x=torch.randn(2,192)
        self.assertTrue(torch.allclose(r.task(r.task(x,ids),ids),x,atol=2e-6))

    def test_joint_map_matches_urdf_forward_kinematics(self):
        def fk(q):
            frames={'pelvis':np.eye(4)}
            pending=list(self.urdf.findall('joint'))
            while pending:
                for j in pending[:]:
                    parent=j.find('parent').get('link')
                    if parent not in frames:continue
                    origin=j.find('origin')
                    t=np.eye(4)
                    if origin is not None:
                        t[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
                        t[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
                    if j.get('type')=='revolute':
                        t[:3,:3]=t[:3,:3]@Rotation.from_rotvec(np.fromstring(j.find('axis').get('xyz'),sep=' ')*q[self.joints.index(j.get('name'))]).as_matrix()
                    frames[j.find('child').get('link')]=frames[parent]@t
                    pending.remove(j)
            return frames
        rng=np.random.default_rng(42)
        reflection=np.diag([1.,-1.,1.])
        for _ in range(10):
            q=rng.normal(0,.3,29)
            mirrored=q[self.reflection.joints.numpy()]*self.reflection.sign.numpy()
            a,b=fk(q),fk(mirrored)
            for name in self.bodies:
                target=a[counterpart(name)]
                np.testing.assert_allclose(b[name][:3,3],reflection@target[:3,3],atol=1e-4)
                np.testing.assert_allclose(b[name][:3,:3],reflection@target[:3,:3]@reflection,atol=1e-4)


if __name__=='__main__':unittest.main()
