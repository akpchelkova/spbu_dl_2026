# coding: utf-8
# Generated from ART_SEG_RUN_KAGGLE.ipynb; requires Kaggle input dataset.
import sys, subprocess, importlib.util
if importlib.util.find_spec('segmentation_models_pytorch') is None:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'segmentation-models-pytorch==0.5.0'])
import torch
import segmentation_models_pytorch as smp
print('PyTorch:', torch.__version__, '| SMP:', smp.__version__)
print('CUDA:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0), '| GPU count:', torch.cuda.device_count())
else:
    print('ВНИМАНИЕ: CPU. Для полного обучения включите GPU в Settings.')


import os, gc, io, csv, json, random, zipfile, math, time, warnings
from pathlib import Path, PurePosixPath
from collections import Counter
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm

SEED = 2026
SIZE = 384
BATCH_SIZE = 6    # при CUDA OOM поменять на 3 и запустить новую версию
WORKERS = 2
VAL_FRACTION = 0.15
EPOCHS_UNET = 18
EPOCHS_DEEPLAB = 14
PATIENCE = 5
RUN_SECOND_MODEL = True  # True: две модели и выбор ансамбля; False: только U-Net
PRETRAINED_ENCODER = True  # False — обучение модели полностью с нуля (+ bonus, отдельный эксперимент)
USE_TTA = True           # усреднение исходного и зеркального изображения при инференсе
FAST_TEST = False        # только локальный smoke test, никогда не для финального submission

SCORED = [3, 4, 5, 8, 9, 10, 11, 12, 13, 15, 16, 17]
TRAINABLE = [3, 4, 5, 8, 9, 10, 12, 13, 15, 16, 17]
CLASS_NAMES = {3:'bird', 4:'boat', 5:'bottle', 8:'cat', 9:'chair', 10:'cow',
               11:'dining table', 12:'dog', 13:'horse', 15:'person',
               16:'potted plant', 17:'sheep'}
MODEL_CLASSES = [0] + TRAINABLE
CLASS_TO_IDX = {c:i for i,c in enumerate(MODEL_CLASSES)}
IDX_TO_CLASS = {i:c for c,i in CLASS_TO_IDX.items()}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
assert DEVICE.type == 'cuda' or FAST_TEST, 'Для обучения включите Settings → Accelerator → GPU T4 x2'

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
cv2.setNumThreads(0)
OUT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()
(OUT/'checkpoints').mkdir(parents=True,exist_ok=True)

def find_dataset_root():
    search = [Path('/kaggle/input'), Path.cwd(), Path('/mnt/data')]
    for base in search:
        if not base.exists(): continue
        for d in base.rglob('train_labels'):
            if d.is_dir() and (d.parent/'train').is_dir() and (d.parent/'test').is_dir():
                return d.parent
    zips=[]
    for base in search:
        if base.exists():
            zips += [p for p in base.rglob('*.zip') if 'art-seg' in p.name.lower()]
    if not zips:
        raise FileNotFoundError('Не вижу train, train_labels, test или art-segmentation.zip. Подключите Dataset через Add Input.')
    target=(Path('/kaggle/temp/artseg_data') if Path('/kaggle/temp').is_dir() else OUT/'artseg_data')
    target.mkdir(exist_ok=True)
    zpath=sorted(zips)[0]
    print('Распаковываю:',zpath)
    with zipfile.ZipFile(zpath) as z:
        names=z.namelist()
        for name in names:
            pp=PurePosixPath(name)
            if pp.is_absolute() or '..' in pp.parts: raise ValueError('Небезопасный путь в ZIP: '+name)
        z.extractall(target)
    dirs=[d for d in target.rglob('train_labels') if d.is_dir() and (d.parent/'train').is_dir() and (d.parent/'test').is_dir()]
    if not dirs: raise FileNotFoundError('ZIP распакован, но нет ожидаемых train/train_labels/test.')
    return dirs[0].parent

ROOT=find_dataset_root()
TRAIN_DIR=ROOT/'train'; LABEL_DIR=ROOT/'train_labels'; TEST_DIR=ROOT/'test'
train_paths=sorted(TRAIN_DIR.rglob('*.jpg'))
test_paths=sorted(TEST_DIR.rglob('*.jpg'))
assert len(train_paths)==5677, f'Ожидали 5677 train, найдено {len(train_paths)}'
assert len(test_paths)==718, f'Ожидали 718 test, найдено {len(test_paths)}'
for img_path in train_paths:
    mask_path=LABEL_DIR/img_path.relative_to(TRAIN_DIR).with_suffix('.png')
    if not mask_path.is_file():raise FileNotFoundError(mask_path)
print('DATA:',ROOT)
print('Train:',len(train_paths),'Test:',len(test_paths),'rows submission:',len(test_paths)*len(SCORED))
print('Классы:',SCORED)
print('Приложенный sample_submission.csv НЕ соответствует условиям — не используем его.')


cache_file=OUT/'train_mask_stats.json'
if cache_file.exists():
    records=json.loads(cache_file.read_text(encoding='utf-8'))
else:
    records=[]
    for p in tqdm(train_paths,desc='Аудит train-масок'):
        mpath=LABEL_DIR/p.relative_to(TRAIN_DIR).with_suffix('.png')
        arr=np.asarray(Image.open(mpath))
        vals, cnt=np.unique(arr,return_counts=True)
        stats={str(int(v)):int(n) for v,n in zip(vals,cnt)}
        records.append({'rel':p.relative_to(TRAIN_DIR).as_posix(),'classes':stats})
    cache_file.write_text(json.dumps(records,ensure_ascii=False),encoding='utf-8')
assert len(records)==5677
presence=Counter()
for r in records:
    for k in r['classes']:
        if int(k) in SCORED: presence[int(k)]+=1
print('Сколько train-картин содержат каждый класс:')
for c in SCORED:print(f'{c:2d} {CLASS_NAMES[c]:14s}: {presence[c]}')
assert presence[11]==0, 'Неожиданно появились train-маски класса dining table — обновите конфигурацию.'

def stratum(r):
    found=[int(k) for k in r['classes'] if int(k) in TRAINABLE]
    return str(min(found,key=lambda c:presence[c])) if found else 'none'

strata=[stratum(r) for r in records]
tr_ids,va_ids=train_test_split(np.arange(len(records)), test_size=VAL_FRACTION,
                              random_state=SEED,stratify=strata)
if FAST_TEST:
    tr_ids=tr_ids[:40]; va_ids=va_ids[:16]
train_rec=[records[int(i)] for i in tr_ids]
val_rec=[records[int(i)] for i in va_ids]
print('Train split:',len(train_rec),'Validation:',len(val_rec))
print('Validation c8 (cat):',sum('8' in r['classes'] for r in val_rec))
(OUT/'split_manifest.json').write_text(json.dumps({'seed':SEED,'train':[r['rel'] for r in train_rec],
 'val':[r['rel'] for r in val_rec]},ensure_ascii=False,indent=2),encoding='utf-8')

# Важно: class 11 (dining table) вообще нет в разметке train. Модель не предсказывает этот класс.


MEAN=np.array([0.485,0.456,0.406],dtype=np.float32)
STD=np.array([0.229,0.224,0.225],dtype=np.float32)
LUT=np.zeros(65536,dtype=np.uint8)
for c,i in CLASS_TO_IDX.items():LUT[int(c)]=i

def letterbox_img_mask(img,mask=None,size=SIZE):
    h,w=img.shape[:2]
    scale=min(size/w,size/h)
    nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    x0=(size-nw)//2; y0=(size-nh)//2
    resized=cv2.resize(img,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    result=np.full((size,size,3), 114,dtype=np.uint8)
    result[y0:y0+nh,x0:x0+nw]=resized
    if mask is None:return result,(x0,y0,nw,nh,w,h)
    sm=cv2.resize(mask,(nw,nh),interpolation=cv2.INTER_NEAREST)
    mapped=np.zeros((size,size),dtype=np.uint8)
    mapped[y0:y0+nh,x0:x0+nw]=LUT[np.clip(sm.astype(np.int64),0,65535)]
    return result,mapped

class ArtDataset(Dataset):
    def __init__(self, records=None, paths=None, train=False):
        self.records=records
        self.paths=paths
        self.train=train
    def __len__(self):return len(self.records) if self.records is not None else len(self.paths)
    def __getitem__(self,idx):
        if self.records is not None:
            rec=self.records[idx]; p=TRAIN_DIR/rec['rel']
            mpath=LABEL_DIR/Path(rec['rel']).with_suffix('.png')
            image=np.asarray(Image.open(p).convert('RGB'))
            mask=np.asarray(Image.open(mpath))
            image,mask=letterbox_img_mask(image,mask)
        else:
            p=self.paths[idx]
            original=np.asarray(Image.open(p).convert('RGB'))
            image,geom=letterbox_img_mask(original)
        if self.train:
            if random.random()<0.5:
                image=cv2.flip(image,1)
                mask=cv2.flip(mask,1)
            if random.random()<0.30:
                angle=random.uniform(-12,12)
                aff=cv2.getRotationMatrix2D((SIZE/2,SIZE/2),angle,1.)
                image=cv2.warpAffine(image,aff,(SIZE,SIZE),flags=cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT,borderValue=(114,114,114))
                mask=cv2.warpAffine(mask,aff,(SIZE,SIZE),flags=cv2.INTER_NEAREST,
                      borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            if random.random()<0.8:
                x=image.astype(np.float32)
                x=(x-127.5)*random.uniform(.78,1.22)+127.5
                x=x*random.uniform(.85,1.15)+random.uniform(-10,10)
                image=np.clip(x,0,255).astype(np.uint8)
            if random.random()<0.12: image=cv2.GaussianBlur(image,(3,3),0)
        image=(image.astype(np.float32)/255.-MEAN)/STD
        tensor=torch.from_numpy(image.transpose(2,0,1).copy())
        if self.records is not None:
            return tensor,torch.from_numpy(mask.copy().astype(np.int64))
        return tensor,idx

train_ds=ArtDataset(records=train_rec,train=True)
val_ds=ArtDataset(records=val_rec,train=False)
rare_weight={c: min(4.5,max(0.0,(350/max(1,presence[c]))**0.55 - 0.4)) for c in TRAINABLE}
weights=[]
for r in train_rec:
    selected=[int(k) for k in r['classes'] if int(k) in TRAINABLE]
    weights.append(1.0 + min(8.0,sum(rare_weight[c] for c in selected)))
sampler=WeightedRandomSampler(torch.tensor(weights,dtype=torch.double),len(train_rec),replacement=True)
train_loader=DataLoader(train_ds,batch_size=BATCH_SIZE,sampler=sampler,num_workers=WORKERS,
                        pin_memory=True,persistent_workers=WORKERS>0)
val_loader=DataLoader(val_ds,batch_size=BATCH_SIZE,shuffle=False,num_workers=WORKERS,
                        pin_memory=True,persistent_workers=WORKERS>0)
xb,yb=next(iter(train_loader))
assert xb.shape[1:]==(3,SIZE,SIZE) and yb.shape[1:]==(SIZE,SIZE)
assert int(yb.max())<len(MODEL_CLASSES)
print('BATCH:',list(xb.shape),list(yb.shape),'classes in masks:',MODEL_CLASSES)


SPEC=[('unet_resnet34','unet','resnet34',EPOCHS_UNET)]
if RUN_SECOND_MODEL: SPEC.append(('deeplab_resnet50','deeplab','resnet50',EPOCHS_DEEPLAB))

# 0: background уменьшен, редкие классы слегка усилены.
pixel_freq=np.zeros(len(MODEL_CLASSES),dtype=np.float64)
for r in train_rec:
    for cc,cnt in r['classes'].items():
        c=int(cc)
        if c in CLASS_TO_IDX: pixel_freq[CLASS_TO_IDX[c]]+=int(cnt)
pixel_freq/=max(1,pixel_freq.sum())
class_weights=np.clip((.04/np.maximum(pixel_freq,1e-7))**0.25,.65,3.5).astype(np.float32)
class_weights[0]=.45
CW=torch.tensor(class_weights,device=DEVICE)
print('Class weights:',{str(c):round(float(class_weights[i]),2) for i,c in enumerate(MODEL_CLASSES)})

def create_model(arch,encoder,pretrained=False):
    kw=dict(encoder_name=encoder,encoder_weights='imagenet' if pretrained else None,
            in_channels=3,classes=len(MODEL_CLASSES))
    if arch=='unet': return smp.Unet(**kw)
    if arch=='deeplab':return smp.DeepLabV3Plus(**kw)
    raise ValueError(arch)

def loss_fn(logits,labels):
    ce=F.cross_entropy(logits,labels,weight=CW,label_smoothing=0.02)
    probs=torch.softmax(logits,dim=1)[:,1:]
    onehot=F.one_hot(labels,num_classes=len(MODEL_CLASSES)).permute(0,3,1,2).float()[:,1:]
    intersection=(probs*onehot).sum(dim=(0,2,3))
    denominator=probs.sum(dim=(0,2,3))+onehot.sum(dim=(0,2,3))
    present=onehot.sum(dim=(0,2,3))>0
    dice=(2*intersection+1)/(denominator+1)
    dice_loss=(1-dice[present]).mean() if present.any() else 0.0*ce
    return .72*ce+.28*dice_loss

@torch.no_grad()
def infer_proba(model,xb,tta=False):
    with torch.autocast(device_type=DEVICE.type,enabled=DEVICE.type=='cuda'):
        logits=model(xb)
        if tta:
            logits2=model(torch.flip(xb,dims=[3]))
            logits=(logits+torch.flip(logits2,dims=[3]))/2
    return logits.float().softmax(dim=1)

@torch.no_grad()
def simple_val(model,loader):
    model.eval()
    running=np.zeros((len(TRAINABLE),3),dtype=np.float64)  # sum_dice, positives_sum_dice, positives_count
    n=0
    for x,y in loader:
        x=x.to(DEVICE,non_blocking=True);y=y.to(DEVICE,non_blocking=True)
        probs=infer_proba(model,x)
        pred=probs.argmax(1)
        for j,c in enumerate(TRAINABLE):
            p=pred==CLASS_TO_IDX[c];g=y==CLASS_TO_IDX[c]
            inter=(p&g).sum(dim=(1,2)).float()
            pa=p.sum(dim=(1,2)).float();ga=g.sum(dim=(1,2)).float()
            dice=torch.where(pa+ga==0,torch.ones_like(pa),2*inter/(pa+ga).clamp(min=1))
            running[j,0]+=dice.sum().item()
            valid=ga>0
            running[j,1]+=dice[valid].sum().item()
            running[j,2]+=valid.sum().item()
        n+=len(y)
    # + class11 with val Dice 1.0, because it is absent in the entire train distribution.
    macro=(running[:,0].sum()/n+1.0)/len(SCORED)
    positives=running[:,1].sum()/max(1,running[:,2].sum())
    return float(macro),float(positives)

histories={}
def fit_one(name,arch,encoder,epochs):
    print('\n=== TRAIN',name,'===')
    model=create_model(arch,encoder,pretrained=PRETRAINED_ENCODER).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(1,epochs),eta_min=1.5e-5)
    scaler=torch.amp.GradScaler('cuda',enabled=DEVICE.type=='cuda')
    best=-1e9; best_epoch=-1; no_improve=0; history=[]
    save_path=OUT/'checkpoints'/f'{name}.pt'
    for epoch in range(1,epochs+1):
        tic=time.time();model.train();losses=[]
        for images,masks in tqdm(train_loader,desc=f'{name} epoch {epoch}/{epochs}',leave=False):
            images=images.to(DEVICE,non_blocking=True);masks=masks.to(DEVICE,non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type,enabled=DEVICE.type=='cuda'):
                logits=model(images);loss=loss_fn(logits,masks)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            scaler.step(opt);scaler.update()
            losses.append(loss.item())
        schedule.step()
        val_macro,val_present=simple_val(model,val_loader)
        key=.70*val_macro+.30*val_present  # избегаем выбора модели, предсказывающей только фон
        history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),val_macro_dice=val_macro,
                            val_positive_dice=val_present,selection_metric=key,seconds=round(time.time()-tic,1)))
        print(f'{name} epoch {epoch:02d} | loss {np.mean(losses):.4f} | val macro {val_macro:.5f} | present-only {val_present:.5f} | s {time.time()-tic:.0f}')
        if key>best+1e-4:
            best=key;best_epoch=epoch;no_improve=0
            torch.save({'model_state':model.state_dict(),'arch':arch,'encoder':encoder,
                        'classes':MODEL_CLASSES,'size':SIZE,'epoch':epoch,'seed':SEED},save_path)
        else:
            no_improve+=1
        if no_improve>=PATIENCE:
            print('Early stopping at epoch',epoch);break
    pd.DataFrame(history).to_csv(OUT/f'fit_{name}.csv',index=False)
    histories[name]=history
    print('BEST',name,'epoch',best_epoch,'score',round(best,5),'checkpoint',save_path)
    del model,opt,scaler;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return save_path


CKPTS=[]
name,arch,encoder,ep=SPEC[0]
CKPTS.append(fit_one(name,arch,encoder,1 if FAST_TEST else ep))


if RUN_SECOND_MODEL:
    name,arch,encoder,ep=SPEC[1]
    CKPTS.append(fit_one(name,arch,encoder,1 if FAST_TEST else ep))
print('Checkpoints:',CKPTS)


THRESHOLDS=[.35,.45,.50,.55,.65]
MIN_AREAS=[0.0,.002,.005,.010,.020]
BLENDS=[0.,.25,.5,.75,1.] if len(CKPTS)==2 else [1.]

models=[]
for ckpt_path in CKPTS:
    ckpt=torch.load(ckpt_path,map_location='cpu',weights_only=False)
    model=create_model(ckpt['arch'],ckpt['encoder'],pretrained=False)
    model.load_state_dict(ckpt['model_state'])
    model=model.to(DEVICE).eval();models.append(model)

nc=len(TRAINABLE); nt=len(THRESHOLDS); nw=len(BLENDS); nv=len(val_rec)
PA=np.zeros((nw,nt,nv,nc),dtype=np.int32)
IP=np.zeros_like(PA)
GA=np.zeros((nv,nc),dtype=np.int32)

@torch.inference_mode()
def ensemble_probs(x,blend):
    p0=infer_proba(models[0],x,tta=USE_TTA)
    if len(models)==1:return p0
    p1=infer_proba(models[1],x,tta=USE_TTA)
    return blend*p0+(1-blend)*p1

start=0
for x,y in tqdm(val_loader,desc='Калибровка на отложенной валидации'):
    x=x.to(DEVICE);y=y.to(DEVICE)
    gt=torch.stack([y==CLASS_TO_IDX[c] for c in TRAINABLE],dim=1)
    bs=len(y)
    GA[start:start+bs]=gt.sum((-1,-2)).cpu().numpy()
    p0=infer_proba(models[0],x,tta=USE_TTA)[:,1:]
    p1=infer_proba(models[1],x,tta=USE_TTA)[:,1:] if len(models)>1 else p0
    for wi,alpha in enumerate(BLENDS):
        prob=alpha*p0+(1-alpha)*p1
        for ti,thr in enumerate(THRESHOLDS):
            pr=prob>=thr
            PA[wi,ti,start:start+bs]=pr.sum((-1,-2)).cpu().numpy()
            IP[wi,ti,start:start+bs]=(pr&gt).sum((-1,-2)).cpu().numpy()
    start+=bs
assert start==nv

# Оценка с учетом специального случая: пусто+пусто=1.
def dice_from_counts(p,i,g):
    den=p+g
    return np.where(den==0,1.,(2.*i)/np.maximum(1,den))

fit_rows=[]
for wi,alpha in enumerate(BLENDS):
    params={};scores=[]
    for ci,c in enumerate(TRAINABLE):
        best=(-1.,.5,0.)
        for ti,thr in enumerate(THRESHOLDS):
            for min_area in MIN_AREAS:
                area=PA[wi,ti,:,ci]
                valid=area >= max(1,int(SIZE*SIZE*min_area))
                pp=np.where(valid,area,0)
                ii=np.where(valid,IP[wi,ti,:,ci],0)
                score=float(dice_from_counts(pp,ii,GA[:,ci]).mean())
                if score>best[0]+1e-10:best=(score,thr,min_area)
        params[str(c)]={'dice':best[0],'threshold':best[1],'min_area':best[2]}
        scores.append(best[0])
    full_macro=(sum(scores)+1.)/len(SCORED)  # класс 11 всегда пуст в train и val
    fit_rows.append({'blend_unet_weight':alpha,'macro_val_dice':full_macro,'params':params})
fit_rows.sort(key=lambda r:r['macro_val_dice'],reverse=True)
BEST=fit_rows[0]
pd.DataFrame([{'unet_weight':r['blend_unet_weight'],'val_macro_dice':r['macro_val_dice']} for r in fit_rows]).to_csv(OUT/'validation_blends.csv',index=False)
(OUT/'best_calibration.json').write_text(json.dumps(BEST,ensure_ascii=False,indent=2),encoding='utf-8')
print('BEST blend weight U-Net:',BEST['blend_unet_weight'])
print('Validation mean Dice (all pairs):',round(BEST['macro_val_dice'],5))
print('Примечание: class11 отсутствует в train/val → его dev Dice всегда равен 1 при пустой маске.')
print(pd.DataFrame([{'class':c,'name':CLASS_NAMES[c],**BEST['params'][str(c)]} for c in TRAINABLE]).to_string(index=False))


PALETTE=np.array([
 [15,15,18],[236,114,82],[99,159,233],[238,188,77],[191,126,227],
 [92,193,168],[215,94,159],[133,172,93],[241,147,104],[112,125,220],
 [61,184,198],[171,137,84]],dtype=np.uint8)

def show_labels(prob):
    label=np.zeros(prob.shape[-2:],dtype=np.uint8)
    confidence=np.zeros(prob.shape[-2:],dtype=np.float32)
    for c in TRAINABLE:
        ix=CLASS_TO_IDX[c]
        threshold=BEST['params'][str(c)]['threshold']
        m=(prob[ix]>=threshold)
        if float(m.sum())/m.size < BEST['params'][str(c)]['min_area']:
            continue
        put=m & (prob[ix]>confidence)
        label[put]=ix
        confidence[put]=prob[ix][put]
    return label

chosen=[]
for class_id in [8,17,13,12,4,15]:
    matches=[j for j,r in enumerate(val_rec) if str(class_id) in r['classes']]
    if matches:
        idx=matches[0]
        if idx not in chosen:chosen.append(idx)
for idx in range(len(val_rec)):
    if len(chosen)>=6:break
    if idx not in chosen:chosen.append(idx)
fig,axs=plt.subplots(len(chosen),3,figsize=(13,3.6*len(chosen)),squeeze=False)
for i,idx in enumerate(chosen):
    x,y=val_ds[idx]
    with torch.inference_mode():
        pr=ensemble_probs(x.unsqueeze(0).to(DEVICE),BEST['blend_unet_weight'])[0].cpu().numpy()
    image=(x.permute(1,2,0).numpy()*STD+MEAN).clip(0,1)
    pred=show_labels(pr)
    axes=axs[i]
    axes[0].imshow(image);axes[0].set_title('Вход: '+Path(val_rec[idx]['rel']).name[:28])
    axes[1].imshow(PALETTE[y.numpy()]);axes[1].set_title('Автоматическая train-разметка')
    axes[2].imshow(image);axes[2].imshow(PALETTE[pred],alpha=.56);axes[2].set_title('Предсказание V1')
    for ax in axes:ax.axis('off')
fig.tight_layout()
fig.savefig(OUT/'validation_examples.png',dpi=125,bbox_inches='tight')
plt.show()
print('Сохранено:',OUT/'validation_examples.png')


def rle_encode(mask):
    a=np.asarray(mask,dtype=np.uint8)
    flat=a.reshape(-1,order='F')
    padded=np.concatenate(([0],flat,[0]))
    runs=np.where(padded[1:]!=padded[:-1])[0]+1
    runs[1::2]-=runs[::2]
    return ' '.join(str(v) for v in runs) if len(runs) else '-'

def rle_decode(s,shape):
    if s=='-' or s=='':return np.zeros(shape,dtype=np.uint8)
    a=np.fromstring(s,sep=' ',dtype=np.int64)
    if len(a)%2:raise ValueError('RLE needs even number of integers')
    flat=np.zeros(shape[0]*shape[1],dtype=np.uint8)
    for st,length in zip(a[::2]-1,a[1::2]):
        if st<0 or length<1 or st+length>flat.size:raise ValueError('RLE out of bounds')
        flat[st:st+length]=1
    return flat.reshape(shape,order='F')

probe=np.array([[1,0,1],[1,1,0]],dtype=np.uint8)
assert rle_encode(probe)=='1 2 4 2'
assert np.array_equal(probe,rle_decode(rle_encode(probe),probe.shape))
assert rle_encode(np.zeros((2,3),dtype=np.uint8))=='-'

TEST_DS=ArtDataset(paths=test_paths,train=False)
test_loader=DataLoader(TEST_DS,batch_size=4,shuffle=False,num_workers=WORKERS,pin_memory=True)
rows=[];vis=[]
with torch.inference_mode():
    for x,indices in tqdm(test_loader,desc='Predict test + encode RLE'):
        xb=x.to(DEVICE)
        probs=ensemble_probs(xb,BEST['blend_unet_weight'])
        for j,k in enumerate(indices.tolist()):
            path=test_paths[k]
            img=np.asarray(Image.open(path).convert('RGB'))
            h,w=img.shape[:2]
            _,geom=letterbox_img_mask(img)
            x0,y0,nw,nh,_,_=geom
            im_id=path.relative_to(TEST_DIR).with_suffix('').as_posix()
            for c in SCORED:
                if c==11:
                    encoded='-'  # отсутствует среди всех 5677 обучающих PNG-масок
                else:
                    idx=CLASS_TO_IDX[c]
                    prob=probs[j,idx,y0:y0+nh,x0:x0+nw].float().cpu().numpy()
                    prob=cv2.resize(prob,(w,h),interpolation=cv2.INTER_LINEAR)
                    prm=BEST['params'][str(c)]
                    mask=(prob>=prm['threshold']).astype(np.uint8)
                    if float(mask.sum())/mask.size<prm['min_area']:mask[:]=0
                    encoded=rle_encode(mask)
                rows.append((f'{im_id}_{c}',encoded))

submit=pd.DataFrame(rows,columns=['Id','EncodedPixel'])
submit.to_csv(OUT/'submission.csv',index=False)
assert list(submit.columns)==['Id','EncodedPixel']
expected={p.relative_to(TEST_DIR).with_suffix('').as_posix()+'_'+str(c) for p in test_paths for c in SCORED}
assert len(submit)==718*12==8616 and submit['Id'].is_unique
assert set(submit['Id'])==expected
assert submit['EncodedPixel'].notna().all() and (submit['EncodedPixel'].astype(str).str.len()>0).all()
assert not submit['EncodedPixel'].astype(str).str.contains('nan',case=False).any()
print('SUBMISSION ГОТОВ:',OUT/'submission.csv','| строк:',len(submit),'| ненулевых масок:',int((submit.EncodedPixel!='-').sum()))
print(submit.head(8).to_string(index=False,max_colwidth=90))


result={
  'competition':'Art segmentation (dirty train)',
  'train_images_total':5677,'test_images':718,'training_split':len(train_rec),'validation_split':len(val_rec),
  'scored_classes':SCORED,'trainable_classes':TRAINABLE,'missing_train_class':11,
  'architectures':[{'name':p.name,'size_bytes':p.stat().st_size} for p in CKPTS],
  'pretrained_encoder':PRETRAINED_ENCODER,'trained_from_scratch':not PRETRAINED_ENCODER,
  'validation_macro_dice_approx':BEST['macro_val_dice'],
  'ensemble_unet_weight':BEST['blend_unet_weight'],
  'tta_horizontal_flip':USE_TTA,
  'test_labels_used_for_training':False,'manual_test_labeling':False,
  'submission_rows':len(submit),
}
(OUT/'run_metadata.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
report=f"""# Art segmentation — отчёт об эксперименте

## Данные
- Train: 5 677 картин и 5 677 автоматически размеченных PNG-масок.
- Train/val: {len(train_rec)}/{len(val_rec)} (стратифицированное разбиение, seed={SEED}).
- Test: 718 картин; маски неизвестны и не использовались для обучения.
- Scored classes: {SCORED}. Класс 11 **отсутствует во всей train-разметке** и предсказывается пустым; это ограничение модели.

## Модели и обучение
- U-Net / ResNet34 + {('DeepLabV3+ / ResNet50' if RUN_SECOND_MODEL else 'без второй модели')}.
- ImageNet pretraining encoder: {PRETRAINED_ENCODER}. Декодер обучался на предоставленных картинах.
- Размер изображения: letterbox {SIZE}×{SIZE}, исходное соотношение сторон сохраняется.
- Аугментации: горизонтальный flip, небольшой угол поворота, яркость/контраст и blur.
- Class-aware oversampling, CrossEntropy + Dice loss, AdamW, CosineAnnealingLR, AMP, early stopping.
- Сохранён train/val split, веса лучших эпох, история loss и метрик.

## Валидация и подбор порогов
- Метрика: средний Dice по (изображение, оцениваемый класс), пусто/пусто = 1.
- Настройка ансамбля и постобработки только на validation, без тестовых меток.
- Лучшее приближённое значение mean Dice на validation: **{BEST['macro_val_dice']:.5f}**.
- Вес U-Net: **{BEST['blend_unet_weight']:.2f}**. Для каждого класса отдельно подобраны threshold и min_area.
- Осторожно: validation маски автоматически размечены, а test — точно; результат Kaggle может отличаться.

## Предсказание и формат
- Обработка каждого test-изображения без ручного вмешательства, TTA (flip={USE_TTA}).
- Предсказания восстановлены в оригинальное разрешение, RLE Fortran-order, 1-based, пустые маски = `-`.
- Итоговый `submission.csv`: **8 616** строк, колонки `Id,EncodedPixel`.

## Соблюдение правил и помощь ИИ
- Test не включался в train и не размечался вручную.
- При создании кода, подготовке pipeline, описании эксперимента и отладке использован ChatGPT (ИИ-ассистент).
- Обучение, выбор порогов, генерация CSV автоматизированы в Kaggle Notebook.
- Encoder pretrained: **{PRETRAINED_ENCODER}**; бонус за обучение с нуля возможен только при False.
- Внешние данные Pascal VOC не добавлялись; для такого эксперимента нужны исходники и публикация артефактов.

## Результат на Kaggle
Официальный Kaggle Dice и место: **вставить после отправки submission.csv**.
"""
(OUT/'artseg_report.md').write_text(report,encoding='utf-8')
print('Файлы в Output:')
for p in sorted(OUT.glob('*')):
    if p.is_file():print('-',p.name)
print('=== ГОТОВО. Загружайте submission.csv в соревнование ===')
