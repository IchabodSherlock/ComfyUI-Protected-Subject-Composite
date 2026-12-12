import torch
from __init__ import ProtectedSubjectComposite, TrackSeedMask
p=torch.rand(1,40,40,3).repeat(3,1,1,1); r=torch.ones_like(p)
s=torch.zeros(3,40,40); s[:,8:24,8:24]=1
h=torch.zeros_like(s); h[:,10:13]=1
out,a=ProtectedSubjectComposite().compose(p,r,s,h)
assert torch.equal(out[a==0],p[a==0]) and torch.equal(out[a==1],r[a==1])
m,report=TrackSeedMask().track(p,s[:1],1.5,.8)
assert m.shape==s.shape and (m[-1]-s[0]).abs().mean()<.01
try: ProtectedSubjectComposite().compose(p,r,s[:1])
except ValueError: pass
else: raise AssertionError("broadcast accepted")
