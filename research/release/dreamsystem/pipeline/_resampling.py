# Vendored unchanged from scripts/explore/native_resampling_contract.py (research repository) by scripts/build_release_pipeline.py - do not edit here.
"""Band-limited 100-to-200 Hz conversion on the existing align_corners=False grid.

Experimental only: existing trained checkpoints continue using their original
linear interpolation unless an audit explicitly calls this function.
"""
import torch
import torch.nn.functional as F


def upsample(x):
    if x.ndim!=3 or x.shape[-1]<21:raise ValueError('Batch/channel/time input with at least 21 samples required')
    # The old linear output samples at input coordinates m/2 - 1/4.
    # Use the identical grid, retaining its half-output-sample delay.
    n=torch.arange(-40,41,device=x.device,dtype=x.dtype)
    h=torch.sinc((n-.5)/2)*torch.kaiser_window(81,periodic=False,beta=8.6,device=x.device,dtype=x.dtype)
    h=torch.stack((h,))
    even=torch.arange(81,device=x.device)%2==0
    h=h/torch.where(even,h[:,even].sum(),h[:,~even].sum())
    b,c,t=x.shape
    w=F.pad(x.reshape(b*c,1,t),(20,20),mode='reflect')
    y=F.conv_transpose1d(w,h[:,None],stride=2,padding=40)
    return y[:,:,40:40+2*t].reshape(b,c,2*t)


def forward(encoder,x,pos=None):
    # Same REVE token computation as ReveEncoder.forward, only the resampler
    # differs. Do not monkeypatch torch or modify a production checkpoint.
    with torch.autocast(device_type=x.device.type,enabled=False):
        x=upsample(x.float())
    if encoder.seconds*200>x.shape[-1]:x=F.pad(x,(0,encoder.seconds*200-x.shape[-1]))
    pos=(encoder.pos if pos is None else pos).to(x.device)
    h=encoder.backbone(x,pos=pos.unsqueeze(0).expand(len(x),-1,-1),return_features=True)['features']
    tokens=h.flatten(1,2);query=encoder.backbone.cls_query_token.reshape(1,1,-1).to(tokens.dtype)
    att=torch.softmax((tokens@query.transpose(1,2)).squeeze(-1)/encoder.dim**.5,dim=-1)
    return torch.cat([(att.unsqueeze(-1)*tokens).sum(1),tokens.mean(1)],dim=-1)
