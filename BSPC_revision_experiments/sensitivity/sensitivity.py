"""Frozen-checkpoint sensitivity and optional, explicitly requested full retraining."""

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[2]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT

import argparse
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate_multiseed import ROOT, TRAIN_CSV, TEST_CSV, models, TruePatientLevelDataset, seg_metrics, calculate_classification_metrics, sha


def model_for(dim):
    original = models.convnext_tiny
    with patch.object(models, 'convnext_tiny', side_effect=lambda **kw: original(weights=None)):
        return models.Model_Full(concept_dim=dim)


def evaluate(checkpoint, dim, configurations, outdir):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dataset = TruePatientLevelDataset(str(DATA_ROOT / 'PreprocessedTestData'), str(TEST_CSV), str(TRAIN_CSV))
    loader = DataLoader(dataset,batch_size=2,shuffle=False)
    model = model_for(dim)
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    model = model.cuda().eval()
    summaries = []
    for epsilon,iters in configurations:
        tag=f'eps{epsilon:g}_iters{iters}'
        dest=outdir/tag
        dest.mkdir(parents=True,exist_ok=True)
        model.sa_ot.epsilon,model.sa_ot.iters=epsilon,iters
        captured={}
        def hook(module, inputs, output):
            fb,fc=inputs
            q=F.normalize(module.proj_q(fc.float()).flatten(2).transpose(1,2),dim=-1)
            k=F.normalize(module.proj_k(fb.float()).flatten(2).transpose(1,2),dim=-1)
            cost=1-torch.bmm(q,k.transpose(1,2))
            kernel=torch.exp(-cost/epsilon)
            u=v=torch.ones(cost.shape[0],64,device=cost.device)/64
            for _ in range(iters):
                u=1/(torch.bmm(kernel,v.unsqueeze(-1)).squeeze(-1)+1e-7)
                v=1/(torch.bmm(kernel.transpose(1,2),u.unsqueeze(-1)).squeeze(-1)+1e-7)
            plan=u.unsqueeze(-1)*kernel*v.unsqueeze(1)
            weights=plan/(plan.sum(-1,keepdim=True)+1e-12)
            warped=F.normalize(torch.bmm(weights,k),dim=-1)
            captured['before']=(1-(q*k).sum(-1)).mean(-1).cpu().numpy()
            captured['after']=(1-(q*warped).sum(-1)).mean(-1).cpu().numpy()
            captured['entropy']=(-(weights*(weights+1e-12).log()).sum(-1).mean(-1)/np.log(64)).cpu().numpy()
            captured['maps']=(fb.float().norm(dim=1).cpu().numpy(),fc.float().norm(dim=1).cpu().numpy(),output.float().norm(dim=1).cpu().numpy(),weights.cpu().numpy())
        handle=model.sa_ot.register_forward_hook(hook)
        rows=[]
        examples=0
        start=time.time()
        with torch.inference_mode():
            for batch in loader:
                out=model(*(batch[k].cuda() for k in ['pb','pc','ubs','uv','bm']))
                probs=out[4].sigmoid().cpu().numpy().ravel()
                masks=out[0].sigmoid().cpu().numpy()[:,0]
                for i,key in enumerate(batch['patient']):
                    row=dict(Record=key,Image=batch['pc_f'][i],TrueCEUSPair='zy_left' in batch['pc_f'][i].lower(),GT=int(batch['mal'][i].item()),Prob=float(probs[i]))
                    row.update(seg_metrics(masks[i],batch['mask_gt'][i,0].numpy()))
                    row.update(CosineDiscrepancyBefore=float(captured['before'][i]),CosineDiscrepancyAfter=float(captured['after'][i]),NormalizedTransportEntropy=float(captured['entropy'][i]))
                    rows.append(row)
                # First three batch-first true CEUS targets, selected without outcomes.
                candidates=[0] if 'zy_left' in batch['pc_f'][0].lower() else []
                if examples<3 and candidates and epsilon==.1 and iters==5:
                    fig,axs=plt.subplots(1,4,figsize=(12,3))
                    for ax,arr,title in zip(axs,captured['maps'],['B-mode feature norm','CEUS feature norm','SA-OT output feature norm','Row-normalized transport']):
                        ax.imshow(arr[candidates[0]],cmap='viridis'); ax.set_title(title,fontsize=9); ax.axis('off')
                    fig.tight_layout(); fig.savefig(dest/f'alignment_example_{examples+1}.png',dpi=160); plt.close(fig)
                    examples+=1
        handle.remove()
        frame=pd.DataFrame(rows)
        frame.to_csv(dest/'image_predictions.csv',index=False)
        rec=frame.groupby('Record').agg(GT=('GT','first'),Prob=('Prob','mean'))
        rec.to_csv(dest/'record_predictions.csv')
        result=dict(Epsilon=epsilon,Iterations=iters,Seconds=time.time()-start,**calculate_classification_metrics(rec.GT,rec.Prob))
        result['DSC']=float(frame.DSC.mean())
        paired=frame[frame.TrueCEUSPair]
        assert len(paired)==67
        result.update({k:float(paired[k].mean()) for k in ['CosineDiscrepancyBefore','CosineDiscrepancyAfter','NormalizedTransportEntropy']})
        summaries.append(result)
        print(tag, result,flush=True)
    pd.DataFrame(summaries).to_csv(outdir/'sensitivity_summary.csv',index=False)
    (outdir/'protocol.json').write_text(json.dumps({'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'test_csv_sha256':sha(TEST_CSV),'concept_dim':dim,
        'scope':'Frozen-checkpoint inference perturbation, not retrained hyperparameter selection. Feature cosine discrepancy is an internal consistency proxy, not landmark or anatomical registration error. No test configuration is selected for reporting as the best model.',
        'aggregation':'266 legacy image-wise segmentation evaluations; classifier probabilities averaged over 67 record IDs. Feature alignment proxies use only the 67 true paired CEUS targets.'},indent=2),encoding='utf-8')


def train(args):
    import train_ablation as training
    config=dict(concept_dim=args.concept_dim,lambda_ortho=args.lambda_ortho,epsilon=args.epsilon,iters=args.iters,epochs=args.epochs,seed=args.seed)
    tag=f'd{args.concept_dim}_lambda{args.lambda_ortho:g}_eps{args.epsilon:g}_iters{args.iters}'
    root=HERE/'training_results'/tag
    configfile=root/f'config_seed{args.seed}.json'
    if args.dry_run:
        print(json.dumps(config,indent=2)); print(root); return
    root.mkdir(parents=True,exist_ok=True)
    if configfile.exists() and json.loads(configfile.read_text()) != config:
        raise ValueError('Refusing to reuse an incompatible run configuration')
    configfile.write_text(json.dumps(config,indent=2),encoding='utf-8')
    class ConfiguredFull(models.Model_Full):
        def __init__(self):
            super().__init__(concept_dim=args.concept_dim)
            self.sa_ot.epsilon=args.epsilon
            self.sa_ot.iters=args.iters
        def forward(self,*inputs):
            a,b,penalty,c,d=super().forward(*inputs)
            # The existing trainer multiplies this returned term by 0.05.
            return a,b,penalty*(args.lambda_ortho/.05),c,d
    training.Model_Full=ConfiguredFull
    training.train('Full',seed=args.seed,epochs=args.epochs,save_root=str(root),resume=True)
    evaluate(root/f'Full_seed{args.seed}'/'best_combined_model.pth',args.concept_dim,[(args.epsilon,args.iters)],root/f'evaluation_seed{args.seed}')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['inference','train'],default='inference')
    p.add_argument('--concept-dim',type=int,default=128)
    p.add_argument('--lambda-ortho',type=float,default=.05)
    p.add_argument('--epsilon',type=float,default=.1)
    p.add_argument('--iters',type=int,default=5)
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--epochs',type=int,default=200)
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    if args.mode=='train':
        train(args)
    else:
        ckpt=HERE.parent/'multiseed_results'/f'Full_seed{args.seed}'/'best_combined_model.pth'
        configs=[(.1,5),(.05,5),(.2,5),(.1,3),(.1,10)]
        if args.dry_run:
            print(ckpt,configs)
        else:
            evaluate(ckpt,128,configs,HERE/f'fast_results_seed{args.seed}')
