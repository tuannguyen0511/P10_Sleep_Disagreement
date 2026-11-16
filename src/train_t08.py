"""T08 fixed protocol, 1 seed, CPU only: HMC M1/M2 train and classification eval.

No import or reading of t07_votes.npz. No entropy/disagreement measures.
All test/target evaluation happens in evaluate_models(), never during training.
"""
from __future__ import annotations
import copy
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any
import h5py
import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score
from torch import nn
from torch.utils.data import Dataset, DataLoader

from model_cnn_v2 import TinyCNN1DV2
from extract_hmc import _publish
from audit_t06 import (_metrics, _majority, _kappa, _read_manual_votes,
                        file_sha256, STAGES)

SEED=42
BATCH_SIZE=256
EPOCHS_MAX=50
PATIENCE=10
LR=1e-3
THREADS=4


def split_hmc(hmc_h5: Path, out_json:Path) -> dict:
    if out_json.exists():raise FileExistsError(f'T08_SPLIT_ALREADY_FROZEN={out_json}')
    with h5py.File(hmc_h5,'r') as f:
        groups=sorted(f['data'])
        if len(groups) < 20: raise ValueError('T08_TOO_FEW_HMC_RECORDINGS')
        for g in groups:
            if f['data'][g]['epochs'].shape[1:] != (3,3000):
                raise ValueError(f'T08_HMC_3CH_EXPECTED={g}')
    rng=np.random.default_rng(SEED)
    perm=[groups[i] for i in rng.permutation(len(groups))]
    ntrain=round(len(perm)*.8)
    nval=round(len(perm)*.1)
    split={'train':perm[:ntrain],'val':perm[ntrain:ntrain+nval],
           'test':perm[ntrain+nval:]}
    assert len(set(sum(split.values(),[]))) == len(groups)
    counts={}
    with h5py.File(hmc_h5,'r') as f:
        for part, names in split.items():
            c=np.zeros(5,dtype=np.int64)
            for g in names: c+=np.bincount(f['data'][g]['labels'][:],minlength=5)
            counts[part]={'recordings':len(names),'epochs':int(c.sum()),'stages':dict(zip(STAGES,map(int,c)))}
            if not c.sum():raise RuntimeError(f'EMPTY_HMC_SPLIT={part}')
    data={'seed':SEED,'assumption':'Each HMC SNxxx recording is treated as an independent patient; not independently certified',
          'source_h5_sha256':file_sha256(hmc_h5),**split,'summary':counts}
    tmp=out_json.with_name(f'.{out_json.name}.tmp.{os.getpid()}')
    try:
        with tmp.open('x',encoding='utf-8') as fp:
            json.dump(data,fp,indent=2)
        _publish(tmp,out_json)
    finally:
        if tmp.exists():tmp.unlink()
    print('T08_SPLITS='+json.dumps(counts,ensure_ascii=False),flush=True)
    return data


class HMCData(Dataset):
    """Load one split in RAM once; per-channel per-epoch T03 float32 normalization."""
    def __init__(self, path:Path, keys:list[str], channels:int):
        if channels not in (1,3) or not keys or len(keys)!=len(set(keys)):
            raise ValueError('T08_DATASET_KEYS_OR_CHANNELS_INVALID')
        self.in_channels=channels
        with h5py.File(path,'r') as h5:
            total=sum(len(h5['data'][k]['labels']) for k in keys)
            self.epochs=np.empty((total,channels,3000),dtype=np.float32)
            self.labels=np.empty(total,dtype=np.int64)
            self.ids=np.empty(total,dtype='U16')
            self.epoch_indices=np.empty(total,dtype=np.int32)
            ptr=0
            for key in keys:
                gp=h5['data'][key]
                y=gp['labels'][:]
                n=len(y)
                if n<1 or gp['epochs'].shape != (n,3,3000) or np.any((y<0)|(y>4)):
                    raise ValueError(f'T08_DATASET_INVALID={key}')
                x=gp['epochs'][:]
                self.epochs[ptr:ptr+n] = x[:,:channels,:]
                self.labels[ptr:ptr+n]=y
                self.ids[ptr:ptr+n]=key
                self.epoch_indices[ptr:ptr+n]=gp['epoch_indices'][:]
                ptr+=n
        if ptr!=total or not np.isfinite(self.epochs).all():
            raise ValueError('T08_DATASET_FINITE_OR_COUNT_ERROR')

    def __len__(self):return len(self.labels)

    def __getitem__(self,i):
        x=self.epochs[i].copy()
        mean=x.mean(axis=1,keepdims=True)
        std=x.std(axis=1,keepdims=True)
        x=(x-mean)/(std+np.float32(1e-8))
        return torch.from_numpy(x),torch.tensor(int(self.labels[i]),dtype=torch.long)


def set_seed(seed:int=SEED):
    if seed!=SEED:raise ValueError('T08_FROZEN_SEED_42_ONLY')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(THREADS)


@torch.no_grad()
def _infer(model:nn.Module, matrix:np.ndarray, channels:int, batch_size:int=256) -> tuple[np.ndarray,np.ndarray]:
    model.eval();out=[];pred=[]
    for start in range(0,len(matrix),batch_size):
        x=np.asarray(matrix[start:start+batch_size],dtype='f4')
        if x.ndim!=3 or x.shape[1:]!=(channels,3000) or not np.isfinite(x).all():
            raise ValueError('T08_INFERENCE_SHAPE_INVALID')
        mu=x.mean(axis=2,keepdims=True);std=x.std(axis=2,keepdims=True)
        x=(x-mu)/(std+np.float32(1e-8))
        z=model(torch.from_numpy(x)).cpu().numpy().astype('f4')
        out.append(z)
    if not out:raise ValueError('T08_INFERENCE_EMPTY')
    return np.concatenate(out,axis=0),None


def _eval_h5(model:nn.Module, h5:Path, keys:list[str], channels:int) ->dict:
    """Chunked reads, preserving keys and original epoch indices."""
    logits=[];labels=[];ids=[];indices=[]
    with h5py.File(h5,'r') as f:
        for key in keys:
            gp=f['data'][key]
            yy=gp['labels'][:].astype('i1')
            ix=gp['epoch_indices'][:].astype('i4')
            for s in range(0,len(yy),512):
                e=min(len(yy),s+512)
                l,_=_infer(model,gp['epochs'][s:e,:channels,:],channels)
                logits.append(l)
                labels.append(yy[s:e])
                ids.append(np.full(e-s,key,dtype='U32'))
                indices.append(ix[s:e])
    return {'logits':np.concatenate(logits),'labels':np.concatenate(labels),
            'psg_id':np.concatenate(ids),'epoch_idx':np.concatenate(indices)}


def _model_from_ckpt(ckpt_path:Path,channels:int) -> tuple[nn.Module,dict]:
    obj=torch.load(ckpt_path,map_location='cpu',weights_only=True)
    if (obj.get('architecture')!='TinyCNN1DV2' or obj.get('seed')!=42
        or obj.get('in_channels')!=channels or obj.get('loss')!='unweighted_cross_entropy'):
        raise ValueError(f'T08_CHECKPOINT_METADATA_INVALID={ckpt_path}')
    model=TinyCNN1DV2(channels).cpu()
    model.load_state_dict(obj['state_dict'],strict=True)
    return model.eval(),obj


def train_one(hmc_h5:Path, split_json:Path, model_out:Path, model_type:str)->dict:
    if model_type not in ('M1','M2'):raise ValueError('MODEL_ONLY_M1_OR_M2')
    if model_out.exists():raise FileExistsError(f'T08_MODEL_FROZEN_NO_RETRAIN={model_out}')
    set_seed(SEED)
    channels=1 if model_type=='M1' else 3
    split=json.loads(split_json.read_text(encoding='utf-8'))
    if split['seed']!=42 or file_sha256(hmc_h5)!=split['source_h5_sha256']:
        raise ValueError('T08_FROZEN_HMC_SPLIT_MISMATCH')
    # Test is not loaded or inspected until evaluate_models(), never during training.
    train=HMCData(hmc_h5,split['train'],channels)
    val=HMCData(hmc_h5,split['val'],channels)
    try:
        loader=DataLoader(train,batch_size=BATCH_SIZE,shuffle=True,num_workers=0,pin_memory=False,
                          generator=torch.Generator().manual_seed(SEED))
        model=TinyCNN1DV2(channels)
        params=sum(p.numel() for p in model.parameters())
        if channels==1 and params!=84837:raise ValueError('T08_M1_PARAMETER_COUNT_MISMATCH')
        criterion=nn.CrossEntropyLoss()
        optimizer=torch.optim.Adam(model.parameters(),lr=LR)
        scheduler=torch.optim.lr_scheduler.StepLR(optimizer,step_size=20,gamma=0.1)
        history=[];best_k=-float('inf');best_ep=0;best_state=None;stale=0
        t0=time.perf_counter()
        print(f'T08_TRAIN_START={model_type};SEED=42;PARAMS={params};THREADS=4;'
              f'TRAIN_EPOCHS={len(train)};VAL_EPOCHS={len(val)};LOSS=UNWEIGHTED_CE',flush=True)
        for ep in range(1,EPOCHS_MAX+1):
            model.train();loss_sum=0.;n_seen=0
            for x,y in loader:
                optimizer.zero_grad(set_to_none=True)
                z=model(x);loss=criterion(z,y)
                loss.backward();optimizer.step()
                loss_sum+=float(loss.item())*len(y);n_seen+=len(y)
            model.eval()
            val_logits,_=_infer(model,val.epochs,channels)
            val_k=float(cohen_kappa_score(val.labels,np.argmax(val_logits,axis=1),labels=list(range(5))))
            if not np.isfinite(val_k):raise ValueError('T08_VALIDATION_KAPPA_NONFINITE')
            history.append({'epoch':ep,'loss':loss_sum/n_seen,'val_kappa':val_k})
            if val_k > best_k+1e-12:
                best_k=val_k;best_ep=ep;stale=0
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:stale+=1
            scheduler.step()
            print(f'T08_{model_type}_EPOCH={ep}/{EPOCHS_MAX};TRAIN_LOSS={loss_sum/n_seen:.6f};'
                  f'VAL_KAPPA={val_k:.6f};BEST_VAL_KAPPA={best_k:.6f};'
                  f'BEST_EPOCH={best_ep};PATIENCE_LEFT={PATIENCE-stale}',flush=True)
            if stale>=PATIENCE:
                print(f'T08_{model_type}_EARLY_STOP={ep}',flush=True)
                break
        elapsed=time.perf_counter()-t0
        assert best_state is not None
        metadata={'architecture':'TinyCNN1DV2','in_channels':channels,'seed':SEED,
                  'loss':'unweighted_cross_entropy','optimizer':'Adam','lr':LR,
                  'batch_size':BATCH_SIZE,'scheduler':'StepLR(20,0.1)','patience':PATIENCE,
                  'epochs_max':EPOCHS_MAX,'epochs_run':len(history),'best_epoch':best_ep,
                  'best_val_kappa':best_k,'train_wall_s':elapsed,'history':history,
                  'n_params':params,'source_hmc_h5_sha256':split['source_h5_sha256'],
                  'split_sha256':file_sha256(split_json),'state_dict':best_state}
        tmp=model_out.with_name(f'.{model_out.name}.tmp.{os.getpid()}')
        try:
            torch.save(metadata,tmp)
            # Trusted locally generated weights-only checkpoint, strict readback.
            check=torch.load(tmp,map_location='cpu',weights_only=True)
            TinyCNN1DV2(channels).load_state_dict(check['state_dict'],strict=True)
            print(f'T08_{model_type}_CHECKPOINT_READBACK=PASS',flush=True)
            _publish(tmp,model_out)
        finally:
            if tmp.exists():tmp.unlink()
        print(f'T08_{model_type}_TRAIN_COMPLETED=YES;BEST_EPOCH={best_ep};'
              f'BEST_VAL_KAPPA={best_k:.6f};TRAIN_WALL_S={elapsed:.2f};'
              f'MODEL_SHA256={file_sha256(model_out)}',flush=True)
        return {k:v for k,v in metadata.items() if k!='state_dict'}
    finally:
        del train,val


def _npz_publish(path:Path,**values):
    if path.exists():raise FileExistsError(f'T08_PRED_ALREADY_EXISTS={path}')
    tmp=path.with_name(f'.{path.stem}.tmp.{os.getpid()}.npz')
    try:
        np.savez_compressed(tmp,**values)
        _publish(tmp,path)
    finally:
        if tmp.exists():tmp.unlink()


def _json_publish(path:Path,obj:dict):
    if path.exists():raise FileExistsError(f'T08_METRICS_ALREADY_EXISTS={path}')
    tmp=path.with_name(f'.{path.name}.tmp.{os.getpid()}')
    try:
        with tmp.open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,ensure_ascii=False)
        _publish(tmp,path)
    finally:
        if tmp.exists():tmp.unlink()


def evaluate_models(hmc_h5:Path, psg_h5:Path, frozen_psg_h5:Path,
                    psgipa_root:Path, split_json:Path, m1_pt:Path,m2_pt:Path,
                    val_npz:Path,psg_npz:Path,report_json:Path,eval_lock:Path,
                    human_range:tuple[float,float]) ->dict:
    for dst in (val_npz,psg_npz,report_json,eval_lock):
        if dst.exists():raise FileExistsError(f'T08_EVAL_ALREADY_STARTED_OR_OUTPUT_EXISTS={dst}')
    split=json.loads(split_json.read_text(encoding='utf-8'))
    if split['source_h5_sha256']!=file_sha256(hmc_h5):
        raise ValueError('T08_HMC_CONTENT_CHANGED')
    ck={}
    for name,path,chan in [('M1',m1_pt,1),('M2',m2_pt,3)]:
        model,obj=_model_from_ckpt(path,chan)
        if obj['source_hmc_h5_sha256']!=split['source_h5_sha256'] or obj['split_sha256']!=file_sha256(split_json):
            raise ValueError('T08_CHECKPOINT_HMC_SPLIT_CHANGED')
        ck[name]=(model,obj)
    with h5py.File(psg_h5,'r') as f,h5py.File(frozen_psg_h5,'r') as ref:
        names=sorted(f['data'])
        if names!=sorted(ref['data']) or len(names)!=5:
            raise ValueError('T08_TARGET_H5_NOT_5_MATCHED_RECORDS')
        for name in names:
            if not np.array_equal(f['data'][name]['epoch_indices'][:],ref['data'][name]['epoch_indices'][:]):
                raise ValueError('T08_PSGIPA_TARGET_INDEX_DRIFT')
            if not np.array_equal(f['data'][name]['labels'][:],ref['data'][name]['labels_hard'][:]):
                raise ValueError('T08_PSGIPA_TARGET_LABEL_DRIFT')
    # Crash after the marker requires director audit, preventing test set retesting.
    with eval_lock.open('x',encoding='utf-8') as out:
        json.dump({'seed':42,'status':'started','test_once':True},out)
    set_seed(SEED)
    val_logits={};test_metrics={};psg_metrics={};predictions={}
    print('T08_EVALUATION_STARTED=YES;PSGIPA_EVAL_CLASSIFICATION_ONLY=YES;NO_T07_VOTES=YES',flush=True)
    for model_name,(model,obj) in ck.items():
        c=obj['in_channels']
        val=_eval_h5(model,hmc_h5,split['val'],c)
        test=_eval_h5(model,hmc_h5,split['test'],c)
        target=_eval_h5(model,psg_h5,names,c)
        val_logits[model_name]=val
        yp=np.argmax(test['logits'],axis=1)
        test_metrics[model_name]=_metrics(test['labels'],yp)
        pred=np.argmax(target['logits'],axis=1).astype('i1')
        predictions[model_name]=pred
        print(f'T08_{model_name}_HMC_TEST_KAPPA={test_metrics[model_name]["kappa"]:.6f};'
              f'ACCURACY={test_metrics[model_name]["accuracy"]:.6f};'
              f'MACRO_F1={test_metrics[model_name]["macro_f1"]:.6f}',flush=True)
        if model_name=='M1':first_target=target
        else:
            if not (np.array_equal(first_target['labels'],target['labels']) and
                    np.array_equal(first_target['epoch_idx'],target['epoch_idx']) and
                    np.array_equal(first_target['psg_id'],target['psg_id'])):
                raise RuntimeError('T08_TARGET_INFERENCE_ORDER_DIFFERENT')
    # Frozen T06 manual votes reconstructed, NEVER use T07 votes/semiauto/auto.
    votes=_read_manual_votes({'psg_root':psgipa_root,'psg_h5':frozen_psg_h5},names)
    majority,tie,_=_majority(votes)
    if len(majority)!=len(first_target['labels']):
        raise ValueError('T08_VOTE_LENGTH_MISMATCH')
    for model_name,pred in predictions.items():
        ok=~tie
        overall=_metrics(majority[ok],pred[ok])
        by_psg={}
        for name in names:
            take=(first_target['psg_id']==name)&ok
            by_psg[name]={'n_epochs':int(take.sum()),'kappa':_kappa(majority[take],pred[take])}
        vals=[]
        for s in range(12):
            loo,loo_tie,_=_majority(np.delete(votes,s,axis=0))
            good=(votes[s]>=0)&(~loo_tie)
            vals.append(_kappa(loo[good],pred[good]))
        avg=float(np.mean(vals))
        psg_metrics[model_name]={'overall':overall,'per_psg':by_psg,
                                 'manual_majority_ties_excluded':int(tie.sum()),
                                 'mean_kappa_vs_11_human_consensus':avg,
                                 'per_scorer_loo_kappa':vals,
                                 'position_vs_T06_human_range':('below' if avg<human_range[0] else
                                                               'above' if avg>human_range[1] else 'inside')}
        print(f'T08_{model_name}_PSGIPA_KAPPA={overall["kappa"]:.6f};'
              f'ACC={overall["accuracy"]:.6f};MACRO_F1={overall["macro_f1"]:.6f};'
              f'LOO_MEAN_KAPPA={avg:.6f};TIES_EXCLUDED={int(tie.sum())}',flush=True)
    k2=psg_metrics['M2']['mean_kappa_vs_11_human_consensus']
    gate={'G6a_M2_kappa_ge_065':'PASS' if k2>=.65 else 'FAIL',
          'G6b_M2_within_human_LOO_range':'PASS' if human_range[0]<=k2<=human_range[1] else 'FAIL',
          'M2_kappa_vs_LOO_11':k2,'human_loo_bounds':human_range,
          'M1_kappa_vs_LOO_11':psg_metrics['M1']['mean_kappa_vs_11_human_consensus']}
    report={'protocol':'P10-T08 v2, 1 seed 42','source':'HMC 1.1',
            'freeze_train':{key:{k:v for k,v in obj.items() if k!='state_dict'} for key,(model,obj) in ck.items()},
            'hmc_split_summary':split['summary'],'hmc_test':test_metrics,'psgipa':psg_metrics,
            'G6':gate,'source_artifact_sha256':{'hmc_raw3':file_sha256(hmc_h5),
              'psgipa_raw3':file_sha256(psg_h5),'m1_model':file_sha256(m1_pt),
              'm2_model':file_sha256(m2_pt),'hmc_split':file_sha256(split_json)},
            'psgipa_evaluation_only':True,'no_training_on_psgipa':True,
            'only_classification_psgipa':True,'HB1_HB4_evaluated':False,'test_evaluated_once':True}
    _npz_publish(val_npz,**{'M1_logits':val_logits['M1']['logits'],
                             'M2_logits':val_logits['M2']['logits'],
                             'labels':val_logits['M1']['labels'],
                             'psg_id':val_logits['M1']['psg_id'],
                             'epoch_idx':val_logits['M1']['epoch_idx']})
    if not np.array_equal(val_logits['M1']['labels'],val_logits['M2']['labels']):
        raise ValueError('T08_VAL_LABEL_ALIGNMENT_FAIL')
    _npz_publish(psg_npz,**{'M1_logits':first_target['logits'],
                             'M2_logits':target['logits'],
                             'M1_probs':torch.softmax(torch.from_numpy(first_target['logits']),dim=1).numpy().astype('f4'),
                             'M2_probs':torch.softmax(torch.from_numpy(target['logits']),dim=1).numpy().astype('f4'),
                             'psg_id':first_target['psg_id'],
                             'epoch_idx':first_target['epoch_idx']})
    _json_publish(report_json,report)
    # Marker stays as provenance. It must not authorize additional evaluation.
    print('T08_G6='+json.dumps(gate,default=float),flush=True)
    print(f'T08_OUTPUT_VAL={val_npz};SHA256={file_sha256(val_npz)}',flush=True)
    print(f'T08_OUTPUT_PSG={psg_npz};SHA256={file_sha256(psg_npz)}',flush=True)
    print(f'T08_OUTPUT_REPORT={report_json};SHA256={file_sha256(report_json)}',flush=True)
    print('T08_EVALUATION_COMPLETE=YES;PSGIPA_DISAGREEMENT_STATS=NO;NO_T07_VOTES=YES',flush=True)
    return report
