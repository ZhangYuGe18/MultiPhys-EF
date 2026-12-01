"""Train the appearance network on a supplied patient-level training split."""
import argparse
import os
import numpy as np
import pandas as pd
import torch
from torch import nn
from echolvef.models import Stage2MTLModel
from echolvef.data import MEAN, STD, CLIP_LEN, N_CLIPS

def clip_indices(T, train):
    cs=[]
    for i in range(N_CLIPS):
        if T>=CLIP_LEN:
            seg=max(1,(T-CLIP_LEN)//max(N_CLIPS-1,1)); st=min(T-CLIP_LEN,i*seg)
            if train: st=int(np.clip(st+np.random.randint(-seg,seg+1),0,T-CLIP_LEN))
            cs.append(np.arange(st,st+CLIP_LEN))
        else:
            cs.append(np.tile(np.arange(T),CLIP_LEN//T+1)[:CLIP_LEN])
    return cs


def load_clips(npy, train):                 # -> (N_CLIPS,16,224,224,3) uint8
    a=np.load(npy); T=a.shape[0]; return np.stack([a[idx] for idx in clip_indices(T,train)])


class DS(torch.utils.data.Dataset):
    def __init__(s, rows, train): s.rows=rows; s.train=train
    def __len__(s): return len(s.rows)
    def __getitem__(s, i):
        p4,p2,ef,pid,cache=s.rows[i]
        c4=load_clips(os.path.join(cache,p4),s.train); c2=load_clips(os.path.join(cache,p2),s.train)
        return torch.from_numpy(c4), torch.from_numpy(c2), np.float32(ef)


def gpu_aug(clips, train):                  # clips (B,N,16,224,224,3) uint8 on GPU -> (B,N,3,16,224,224) normed
    B,N=clips.shape[:2]
    x=clips.permute(0,1,5,2,3,4).float()    # (B,N,3,16,224,224)
    if train:
        BN=B*N; xf=x.reshape(BN,3,CLIP_LEN,224,224)
        # per-clip spatial affine (zoom 0.85-1.1, translate +-8%, rotate +-12deg), same across 16 frames
        ang=(torch.rand(BN,device=x.device)*2-1)*0.209
        sc=0.85+torch.rand(BN,device=x.device)*0.25
        tx=(torch.rand(BN,device=x.device)*2-1)*0.08; ty=(torch.rand(BN,device=x.device)*2-1)*0.08
        cos,sin=torch.cos(ang),torch.sin(ang)
        theta=torch.zeros(BN,2,3,device=x.device)
        theta[:,0,0]=cos/sc; theta[:,0,1]=-sin/sc; theta[:,1,0]=sin/sc; theta[:,1,1]=cos/sc
        theta[:,0,2]=tx; theta[:,1,2]=ty
        # apply same grid to all 16 frames: reshape time into batch
        xt=xf.permute(0,2,1,3,4).reshape(BN*CLIP_LEN,3,224,224)
        grid=nn.functional.affine_grid(theta.repeat_interleave(CLIP_LEN,0),xt.shape,align_corners=False)
        xt=nn.functional.grid_sample(xt,grid,align_corners=False,padding_mode='zeros')
        xf=xt.reshape(BN,CLIP_LEN,3,224,224).permute(0,2,1,3,4)
        # intensity: brightness/contrast/gamma/noise (per clip)
        br=(torch.rand(BN,1,1,1,1,device=x.device)*2-1)*25
        ct=0.8+torch.rand(BN,1,1,1,1,device=x.device)*0.4
        mean=xf.mean((1,2,3,4),keepdim=True)
        xf=(xf-mean)*ct+mean+br
        xf=xf.clamp(0,255)
        g=0.8+torch.rand(BN,1,1,1,1,device=x.device)*0.4
        xf=(xf/255.).clamp(1e-4,1).pow(g)*255.
        xf=xf+torch.randn_like(xf)*6.0
        x=xf.reshape(B,N,3,CLIP_LEN,224,224)
    x=x.clamp(0,255)
    return (x-MEAN.to(x.device))/STD.to(x.device)


def rows_from(df, cache):
    out=[]
    for _,r in df.iterrows():
        p4=r['video_a4c'].replace('.dcm','.npy'); p2=r['video_a2c'].replace('.dcm','.npy')
        if os.path.exists(os.path.join(cache,p4)) and os.path.exists(os.path.join(cache,p2)):
            out.append((p4,p2,float(r['lvef']),str(r['patient_id']),cache))
    return out

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-csv', required=True)
    parser.add_argument('--cache-dir', required=True, help='directory of preprocessed .npy videos')
    parser.add_argument('--base-encoder', required=True)
    parser.add_argument('--source-checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--warmup', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=6)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('CUDA is required for training')
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    df = pd.read_csv(args.train_csv).dropna(subset=['lvef', 'video_a4c', 'video_a2c'])
    rows = rows_from(df, args.cache_dir)
    if len(rows) < args.batch_size:
        parser.error('not enough matching cached biplane videos for a training batch')
    loader = torch.utils.data.DataLoader(DS(rows, True), batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    model = Stage2MTLModel(args.base_encoder, args.source_checkpoint, r=8).cuda()
    for param in model.enc.parameters(): param.requires_grad = False
    head = list(model.temp_attn.parameters()) + list(model.ef_head.parameters())
    loss_fn = nn.SmoothL1Loss(beta=5.0)
    scaler = torch.amp.GradScaler('cuda')
    warm_optimizer = torch.optim.AdamW(head, lr=5e-4, weight_decay=0.01)
    def train_epoch(optimizer, scheduler=None):
        model.train(); total = 0.0
        for c4, c2, target in loader:
            c4, c2, target = c4.cuda(), c2.cuda(), target.cuda()
            with torch.autocast('cuda'):
                pred, _ = model(gpu_aug(c4, True), gpu_aug(c2, True))
                loss = loss_fn(pred, target)
            optimizer.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(optimizer); scaler.update()
            if scheduler is not None: scheduler.step()
            total += loss.detach().item()
        return total / len(loader)
    for epoch in range(args.warmup):
        print(f'warmup {epoch + 1}/{args.warmup}: loss={train_epoch(warm_optimizer):.4f}', flush=True)
    for block in model.enc.blocks[6:16]:
        for param in block.parameters(): param.requires_grad = True
    for param in model.enc.norm.parameters(): param.requires_grad = True
    encoder = [p for p in model.enc.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{'params': encoder, 'lr': 2e-5, 'weight_decay': 0.05}, {'params': head, 'lr': 5e-4, 'weight_decay': 0.01}])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * len(loader))
    for epoch in range(args.epochs):
        loss = train_epoch(optimizer, scheduler)
        print(f'epoch {epoch + 1}/{args.epochs}: loss={loss:.4f}', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({'model_state': model.state_dict(), 'epoch': args.epochs}, args.out)
    print(f'saved {args.out}')

if __name__ == '__main__':
    main()
