# Exact Kaggle Notebook V2.1 code, see notebook for markdown

# ===== CODE CELL 2 =====
import sys, subprocess, importlib.metadata
try:
    installed_smp = importlib.metadata.version('segmentation-models-pytorch')
except importlib.metadata.PackageNotFoundError:
    installed_smp = None
if installed_smp != '0.5.0':
    subprocess.check_call([sys.executable,'-m','pip','install','-q','segmentation-models-pytorch==0.5.0'])
import torch, segmentation_models_pytorch as smp
if smp.__version__ != '0.5.0':
    raise RuntimeError('Нужна segmentation-models-pytorch==0.5.0 для точного чтения весов V1.1; перезапустите с установленной версией.')
print('PyTorch:',torch.__version__,'| SMP:',smp.__version__)
print('CUDA:',torch.cuda.is_available())
if torch.cuda.is_available(): print('GPU:',torch.cuda.get_device_name(0),'| GPUs:',torch.cuda.device_count())
assert torch.cuda.is_available(), 'Включите Settings → Accelerator → GPU T4 x2'

# ===== CODE CELL 4 =====
# V2.1: эта ячейка не зависит от того, сохранились ли импорты первой ячейки.
import sys, subprocess, importlib.metadata
import torch
try:
    smp_version = importlib.metadata.version('segmentation-models-pytorch')
except importlib.metadata.PackageNotFoundError:
    smp_version = None
if smp_version != '0.5.0':
    print('Устанавливаю segmentation-models-pytorch==0.5.0...')
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'segmentation-models-pytorch==0.5.0'])
import segmentation_models_pytorch as smp
assert smp.__version__ == '0.5.0', f'Неожиданная версия segmentation-models-pytorch: {smp.__version__}'
if not torch.cuda.is_available():
    raise RuntimeError('GPU не доступна. Kaggle → Settings → Accelerator → GPU T4 x2')
print('✓ PyTorch:', torch.__version__, '| SMP:', smp.__version__, '| GPU:', torch.cuda.get_device_name(0))

import os, json, zipfile, random, gc, time, shutil
from pathlib import Path, PurePosixPath
from collections import Counter
import numpy as np, pandas as pd, cv2
from PIL import Image
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm

SEED = 2026
SIZE = 512  # увеличение с 384 в V1.1
BATCH_SIZE = 2  # всегда >=2, иначе BatchNorm DeepLabV3+ падает
ACCUM_STEPS = 3
VAL_BATCH = 3
WORKERS = 2
EPOCHS_DEEPLAB = 7
EPOCHS_UNET = 5
PATIENCE = 3
RUN_FINETUNE = True  # False = быстрый пересчёт старых моделей на 512 с новыми порогами
USE_TTA = True
FAST_TEST = False  # только smoke-test; для конкурса оставьте False
SCORED = [3,4,5,8,9,10,11,12,13,15,16,17]
TRAINABLE = [3,4,5,8,9,10,12,13,15,16,17]
CLASS_NAMES = {3:'bird',4:'boat',5:'bottle',8:'cat',9:'chair',10:'cow',11:'dining table',12:'dog',13:'horse',15:'person',16:'potted plant',17:'sheep'}
CLASSES = [0]+TRAINABLE
CID = {c:i for i,c in enumerate(CLASSES)}
DEVICE = torch.device('cuda')
OUT = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()
(OUT/'v2_checkpoints').mkdir(parents=True,exist_ok=True)
for seed_action in (random.seed,np.random.seed,torch.manual_seed): seed_action(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = False
cv2.setNumThreads(0)


def discover_dataset():
    roots=[Path('/kaggle/input'), Path('/mnt/data'), Path.cwd()]
    for base in roots:
        if not base.exists(): continue
        for folder in base.rglob('train_labels'):
            if folder.is_dir() and (folder.parent/'train').is_dir() and (folder.parent/'test').is_dir():
                return folder.parent
    zips=[]
    for base in roots:
        if base.exists():
            zips.extend(p for p in base.rglob('*.zip') if 'art-segmentation' in p.name.lower())
    if not zips: raise FileNotFoundError('Не вижу art-segmentation-source. Подключите Dataset → Add Input')
    target=(Path('/kaggle/temp/artseg_v2') if Path('/kaggle/temp').is_dir() else OUT/'artseg_v2')
    target.mkdir(parents=True,exist_ok=True)
    archive=sorted(zips,key=lambda p:len(str(p)))[0]
    print('Распаковываем:', archive)
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            pp=PurePosixPath(member)
            if pp.is_absolute() or '..' in pp.parts: raise ValueError('Небезопасный ZIP-путь')
        z.extractall(target)
    matches=[p.parent for p in target.rglob('train_labels') if (p.parent/'train').is_dir() and (p.parent/'test').is_dir()]
    if not matches: raise FileNotFoundError('В ZIP не найдены train/, train_labels/, test/')
    return matches[0]

ROOT=discover_dataset()
TRAIN_DIR=ROOT/'train'; LABEL_DIR=ROOT/'train_labels'; TEST_DIR=ROOT/'test'
train_paths=sorted(TRAIN_DIR.rglob('*.jpg'))
test_paths=sorted(TEST_DIR.rglob('*.jpg'))
assert len(train_paths)==5677 and len(test_paths)==718, (len(train_paths),len(test_paths))

input_root=Path('/kaggle/input')
old_dir_candidates=[]
if input_root.is_dir():
    for deeplab in input_root.rglob('deeplab_resnet50.pt'):
        unet=deeplab.parent/'unet_resnet34.pt'
        if unet.is_file(): old_dir_candidates.append(deeplab.parent)
if not old_dir_candidates:
    raise FileNotFoundError('Нет пары checkpoints/unet_resnet34.pt и deeplab_resnet50.pt. Add Input → Notebook Output → успешная V1.1 (0.88402).')
# Если подключено несколько выводов, предпочитаем тот, у которого есть v1.1 submission.csv + run_metadata.json
old_dir_candidates.sort(key=lambda p:(int((p.parent/'run_metadata.json').is_file()),int((p.parent/'submission.csv').is_file()),str(p)),reverse=True)
OLD_CKPT_DIR=old_dir_candidates[0]
OLD_OUTPUT=OLD_CKPT_DIR.parent

# Устаревшие чекпойнты распаковываем только из собственных выходных файлов Kaggle.
def validate_checkpoint(path,arch,encoder):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    assert ck.get('arch')==arch and ck.get('encoder')==encoder, f'Несовместимая архитектура: {path}'
    assert list(ck.get('classes',[]))==CLASSES and int(ck.get('size',-1))==384, 'Не совпадают классы или старый размер 384'
    assert isinstance(ck.get('model_state'),dict)
    return ck

_ = validate_checkpoint(OLD_CKPT_DIR/'unet_resnet34.pt','unet','resnet34')
del _
_ = validate_checkpoint(OLD_CKPT_DIR/'deeplab_resnet50.pt','deeplab','resnet50')
del _
print('✓ Dataset:',ROOT)
print('✓ Train:',len(train_paths),'Test:',len(test_paths),'Expected rows:',len(test_paths)*len(SCORED))
print('✓ V1.1 checkpoint folder:',OLD_CKPT_DIR)
print('✓ Есть обе обученные модели и они совместимы.')
print('✓ Старый score Kaggle (Public): 0.88402; локальная V1.1: 0.90147')

# ===== CODE CELL 6 =====
cache_path=OLD_OUTPUT/'train_mask_stats.json'
if cache_path.is_file():
    records=json.loads(cache_path.read_text(encoding='utf-8'))
else:
    records=[]
    for p in tqdm(train_paths,desc='Аудит масок (если нет кэша V1.1)'):
        a=np.asarray(Image.open(LABEL_DIR/p.relative_to(TRAIN_DIR).with_suffix('.png')))
        vals,counts=np.unique(a,return_counts=True)
        records.append({'rel':p.relative_to(TRAIN_DIR).as_posix(),
                        'classes':{str(int(v)):int(n) for v,n in zip(vals,counts)}})
assert len(records)==len(train_paths)
presence=Counter()
for r in records:
    for key in r['classes']:
        if int(key) in SCORED:presence[int(key)]+=1
assert presence[11]==0, 'В train появился класс 11; нужно пересмотреть код'

manifest_path=OLD_OUTPUT/'split_manifest.json'
if manifest_path.is_file():
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    rel_to_rec={r['rel']:r for r in records}
    train_rec=[rel_to_rec[k] for k in manifest['train']]
    val_rec=[rel_to_rec[k] for k in manifest['val']]
    print('✓ Прочитали ТОЧНОЕ разбиение из V1.1:',manifest_path)
else:
    def stratum(r):
        cc=[int(k) for k in r['classes'] if int(k) in TRAINABLE]
        return str(min(cc,key=lambda c:presence[c])) if cc else 'none'
    tr,va=train_test_split(np.arange(len(records)),test_size=.15,random_state=2026,
                           stratify=[stratum(r) for r in records])
    train_rec=[records[int(i)] for i in tr]
    val_rec=[records[int(i)] for i in va]
    print('✓ Воспроизвели исходное V1.1 разбиение (seed=2026, same strata).')
assert len(train_rec)==4825 and len(val_rec)==852
assert not ({r['rel'] for r in train_rec} & {r['rel'] for r in val_rec})
if FAST_TEST:
    train_rec=train_rec[:32]; val_rec=val_rec[:12]
(OUT/'v2_split_manifest.json').write_text(json.dumps({'train':[r['rel'] for r in train_rec],
 'val':[r['rel'] for r in val_rec],'seed':SEED},ensure_ascii=False,indent=2),encoding='utf-8')

MEAN=np.array([.485,.456,.406],dtype=np.float32)
STD=np.array([.229,.224,.225],dtype=np.float32)
LUT=np.zeros(65536,dtype=np.uint8)
for c,ix in CID.items(): LUT[c]=ix

def letterbox(image,mask=None,size=SIZE):
    h,w=image.shape[:2]
    scale=min(size/w,size/h)
    nw=max(1,int(round(w*scale)));nh=max(1,int(round(h*scale)))
    x0=(size-nw)//2;y0=(size-nh)//2
    resized=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    out=np.full((size,size,3),114,dtype=np.uint8)
    out[y0:y0+nh,x0:x0+nw]=resized
    geom=(x0,y0,nw,nh,w,h)
    if mask is None:return out,geom
    sm=cv2.resize(mask,(nw,nh),interpolation=cv2.INTER_NEAREST)
    masked=np.zeros((size,size),dtype=np.uint8)
    masked[y0:y0+nh,x0:x0+nw]=LUT[np.clip(sm.astype(np.int64),0,65535)]
    return out,masked,geom

class ArtDataset(Dataset):
    def __init__(self,records=None,paths=None,augment=False):
        self.records=records;self.paths=paths;self.augment=augment
    def __len__(self):return len(self.records) if self.records is not None else len(self.paths)
    def __getitem__(self,idx):
        if self.records is not None:
            rel=self.records[idx]['rel']
            image=np.asarray(Image.open(TRAIN_DIR/rel).convert('RGB'))
            mask=np.asarray(Image.open(LABEL_DIR/Path(rel).with_suffix('.png')))
            image,mask,geom=letterbox(image,mask)
        else:
            image=np.asarray(Image.open(self.paths[idx]).convert('RGB'))
            image,geom=letterbox(image)
        if self.augment:
            if random.random()<.50: image=cv2.flip(image,1);mask=cv2.flip(mask,1)
            if random.random()<.25:
                angle=random.uniform(-9,9)
                affine=cv2.getRotationMatrix2D((SIZE/2,SIZE/2),angle,1.)
                image=cv2.warpAffine(image,affine,(SIZE,SIZE),flags=cv2.INTER_LINEAR,borderValue=(114,114,114))
                mask=cv2.warpAffine(mask,affine,(SIZE,SIZE),flags=cv2.INTER_NEAREST,borderValue=0)
            if random.random()<.65:
                image=np.clip((image.astype(np.float32)-127.5)*random.uniform(.84,1.16)
                              +127.5+random.uniform(-12,12),0,255).astype(np.uint8)
            if random.random()<.08:image=cv2.GaussianBlur(image,(3,3),0)
        x=(image.astype(np.float32)/255.-MEAN)/STD
        x=torch.from_numpy(x.transpose(2,0,1).copy())
        if self.records is not None:
            y=torch.from_numpy(mask.copy().astype(np.int64))
            return x,y,torch.tensor(geom,dtype=torch.int32)
        return x,idx,torch.tensor(geom,dtype=torch.int32)

train_ds=ArtDataset(records=train_rec,augment=True)
val_ds=ArtDataset(records=val_rec)
test_ds=ArtDataset(paths=test_paths)
rare_w={c:min(3.5,(450/max(1,presence[c]))**.43) for c in TRAINABLE}
weights=[]
for rec in train_rec:
    present=[int(k) for k in rec['classes'] if int(k) in TRAINABLE]
    weights.append(1.0+min(5.0,sum(max(0,rare_w[c]-1) for c in present)))
sampler=WeightedRandomSampler(torch.tensor(weights,dtype=torch.double),len(train_ds),replacement=True)
train_loader=DataLoader(train_ds,batch_size=BATCH_SIZE,sampler=sampler,num_workers=WORKERS,
                        pin_memory=True,drop_last=True,persistent_workers=WORKERS>0)
val_loader=DataLoader(val_ds,batch_size=VAL_BATCH,shuffle=False,num_workers=WORKERS,
                      pin_memory=True,persistent_workers=WORKERS>0)
assert train_loader.drop_last and BATCH_SIZE>=2
sample=next(iter(train_loader))
assert list(sample[0].shape)==[BATCH_SIZE,3,SIZE,SIZE]
print('✓ Split:',len(train_rec),len(val_rec),'| 512px DataLoader batch:',list(sample[0].shape))
print('✓ BatchNorm fix: drop_last=',train_loader.drop_last)
print('✓ Валидация учитывает размеры изображения и исключает letterbox-поля.')
# Быстрый контроль исходных форм масок и test-изображений до GPU-обучения.
for _idx in [0, min(3,len(val_ds)-1), len(val_ds)-1]:
    _x,_y,_g=val_ds[_idx]
    assert _x.shape == (3,SIZE,SIZE) and _y.shape == (SIZE,SIZE)
    assert 0<=int(_y.min()) and int(_y.max())<len(CLASSES)
    _x0,_y0,_nw,_nh,_w,_h = map(int,_g)
    assert 0<_nw<=SIZE and 0<_nh<=SIZE and 0<=_x0<=SIZE-_nw and 0<=_y0<=SIZE-_nh
_x,_idx,_g=test_ds[0]
assert _x.shape==(3,SIZE,SIZE) and len(_g)==6
print('✓ Preflight: train/val masks and test shapes OK.')


# ===== CODE CELL 8 =====
def create_model(arch,encoder):
    kw=dict(encoder_name=encoder,encoder_weights=None,in_channels=3,classes=len(CLASSES))
    if arch=='unet':return smp.Unet(**kw)
    if arch=='deeplab':return smp.DeepLabV3Plus(**kw)
    raise ValueError(arch)

SOURCE_CKPTS={
 'old_unet':OLD_CKPT_DIR/'unet_resnet34.pt',
 'old_deeplab':OLD_CKPT_DIR/'deeplab_resnet50.pt',
}
# Проверка строгой загрузки, чтобы не запускать обучение на неправильных классах.
for tag,path in SOURCE_CKPTS.items():
    old=torch.load(path,map_location='cpu',weights_only=False)
    m=create_model(old['arch'],old['encoder'])
    m.load_state_dict(old['model_state'],strict=True)
    del m,old
print('✓ Обе модели загружаются без скачивания весов или несовпадения размеров.')

pix=np.zeros(len(CLASSES),dtype=np.float64)
for rec in train_rec:
    for cs,amount in rec['classes'].items():
        c=int(cs)
        if c in CID: pix[CID[c]]+=int(amount)
pix=pix/max(1,pix.sum())
class_weights=np.clip((.04/np.maximum(pix,1e-7))**.23,.65,3.0).astype(np.float32)
class_weights[0]=.5
CW=torch.tensor(class_weights,dtype=torch.float32,device=DEVICE)
print('✓ Class weights:',{CLASS_NAMES[c]:round(float(class_weights[CID[c]]),2) for c in TRAINABLE})

def loss_fn(logits,y):
    ce=F.cross_entropy(logits,y,weight=CW,label_smoothing=.015)
    pr=logits.float().softmax(1)[:,1:]
    hot=F.one_hot(y,num_classes=len(CLASSES)).permute(0,3,1,2).float()[:,1:]
    inter=(pr*hot).sum((0,2,3)); den=pr.sum((0,2,3))+hot.sum((0,2,3))
    present=hot.sum((0,2,3))>0
    soft=(1-(2*inter+1)/(den+1))
    dice=soft[present].mean() if bool(present.any()) else 0*ce
    return .72*ce+.28*dice


# До запуска долгих эпох проверяем реальный forward/backward обеих сетей
# на 512x512 с batch_size=2 (в частности ветку ASPP с BatchNorm).
def gpu_smoke_test():
    xb, yb, _ = next(iter(train_loader))
    assert xb.shape == (BATCH_SIZE, 3, SIZE, SIZE), xb.shape
    assert yb.shape == (BATCH_SIZE, SIZE, SIZE), yb.shape
    assert 0 <= int(yb.min()) and int(yb.max()) < len(CLASSES)
    xb=xb.to(DEVICE, non_blocking=True)
    yb=yb.to(DEVICE, non_blocking=True)
    for name,checkpoint_path in SOURCE_CKPTS.items():
        print('GPU smoke test:', name, '...')
        state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        net = create_model(state['arch'],state['encoder'])
        net.load_state_dict(state['model_state'],strict=True)
        net = net.to(DEVICE).train()
        with torch.autocast(device_type='cuda', enabled=True):
            logits=net(xb)
            assert logits.shape == (BATCH_SIZE,len(CLASSES),SIZE,SIZE), logits.shape
            loss=loss_fn(logits,yb)
        assert bool(torch.isfinite(loss)), f'Нечисловой loss {name}: {loss}'
        loss.backward()
        print('✓', name, 'forward + loss + backward:', round(float(loss.detach()),5))
        del logits,loss,net,state
        gc.collect()
        torch.cuda.empty_cache()
    del xb,yb
    torch.cuda.empty_cache()
    print('✓ ОБЕ АРХИТЕКТУРЫ ПРОВЕРЕНЫ. Можно начинать 512px fine-tuning.')

gpu_smoke_test()


# ===== CODE CELL 10 =====
@torch.inference_mode()
def infer_probs(model,x,flip=True):
    model.eval()
    with torch.autocast(device_type='cuda',enabled=True):
        logits=model(x)
        if flip:
            flipped=model(torch.flip(x,dims=[3]))
            logits=(logits+torch.flip(flipped,dims=[3]))*.5
    return logits.float().softmax(dim=1)

@torch.inference_mode()
def quick_val(model):
    model.eval()
    sum_all=np.zeros(len(TRAINABLE),dtype=np.float64)
    sum_pos=0.; count_pos=0;n=0
    for x,y,geom in val_loader:
        x=x.to(DEVICE,non_blocking=True);y=y.to(DEVICE,non_blocking=True)
        pred=infer_probs(model,x,flip=False).argmax(1)
        for j in range(len(y)):
            x0,y0,nw,nh=[int(v) for v in geom[j][:4]]
            pp=pred[j,y0:y0+nh,x0:x0+nw]
            yy=y[j,y0:y0+nh,x0:x0+nw]
            for k,c in enumerate(TRAINABLE):
                pc=(pp==CID[c]); gt=(yy==CID[c])
                pa=int(pc.sum());ga=int(gt.sum()); inter=int((pc&gt).sum())
                dice=(2*inter/(pa+ga)) if pa+ga else 1.
                sum_all[k]+=dice
                if ga>0:sum_pos+=dice;count_pos+=1
        n+=len(y)
    macro=float((sum_all.sum()/n+1.)/len(SCORED))
    positive=float(sum_pos/max(1,count_pos))
    return macro,positive


def fit_from_base(tag,src,epochs):
    initial=torch.load(src,map_location='cpu',weights_only=False)
    model=create_model(initial['arch'],initial['encoder'])
    model.load_state_dict(initial['model_state'],strict=True)
    model=model.to(DEVICE)
    enc=list(model.encoder.parameters())
    enc_ids={id(p) for p in enc}
    other=[p for p in model.parameters() if id(p) not in enc_ids]
    opt=torch.optim.AdamW([{'params':enc,'lr':2e-5},
                           {'params':other,'lr':8e-5}],weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(1,epochs),eta_min=3e-6)
    scaler=torch.amp.GradScaler('cuda',enabled=True)
    save=OUT/'v2_checkpoints'/f'{tag}_512.pt'
    best=-1e5;stale=0;history=[]
    for epoch in range(1,epochs+1):
        model.train();start=time.time();losses=[];opt.zero_grad(set_to_none=True)
        for k,(x,y,geom) in enumerate(tqdm(train_loader,desc=f'{tag} epoch {epoch}',leave=False)):
            x=x.to(DEVICE,non_blocking=True);y=y.to(DEVICE,non_blocking=True)
            with torch.autocast(device_type='cuda',enabled=True):
                logits=model(x)
                loss=loss_fn(logits,y)
            scaler.scale(loss/ACCUM_STEPS).backward()
            if ((k+1)%ACCUM_STEPS==0) or (k+1==len(train_loader)):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
        sched.step()
        vm,vp=quick_val(model)
        metric=.68*vm+.32*vp
        history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'val_macro':vm,
                        'val_present_only':vp,'selection_metric':metric,'seconds':round(time.time()-start,1)})
        print(f'{tag} epoch {epoch}: loss={np.mean(losses):.4f} | val={vm:.5f} | present={vp:.5f} | metric={metric:.5f}')
        if metric>best+1e-4:
            best=metric;stale=0
            torch.save({'model_state':model.state_dict(),'arch':initial['arch'],
                        'encoder':initial['encoder'],'classes':CLASSES,'size':SIZE,'seed':SEED,
                        'origin_checkpoint':str(src),'epoch':epoch},save)
        else:
            stale+=1
        if stale>=PATIENCE:
            print('Early stopping:',tag,epoch)
            break
    pd.DataFrame(history).to_csv(OUT/f'v2_history_{tag}.csv',index=False)
    del model,opt,scaler,initial
    gc.collect();torch.cuda.empty_cache()
    print('✓ Сохранено:',save)
    return save

# Делаем именно новые checkpoints, а старые сохраняются нетронутыми в Input.
NEW_CKPTS={}
if RUN_FINETUNE:
    NEW_CKPTS['new_deeplab']=fit_from_base('deeplab',SOURCE_CKPTS['old_deeplab'],1 if FAST_TEST else EPOCHS_DEEPLAB)
    NEW_CKPTS['new_unet']=fit_from_base('unet',SOURCE_CKPTS['old_unet'],1 if FAST_TEST else EPOCHS_UNET)
else:
    print('RUN_FINETUNE=False → только обновление инференса и порогов. Новые сети не обучаются.')
print('✓ Набор моделей:',list(SOURCE_CKPTS)+list(NEW_CKPTS))

# ===== CODE CELL 12 =====
MODEL_PATHS={**SOURCE_CKPTS,**NEW_CKPTS}
models={}
for tag,p in MODEL_PATHS.items():
    ck=torch.load(p,map_location='cpu',weights_only=False)
    m=create_model(ck['arch'],ck['encoder'])
    m.load_state_dict(ck['model_state'],strict=True)
    models[tag]=m.to(DEVICE).eval()
    del ck
print('Loaded models:',list(models))

# Фиксированные кандидаты без подгонки по public leaderboard.
if RUN_FINETUNE:
    MODES={
        'old_512':{'old_unet':.25,'old_deeplab':.75},
        'new_512':{'new_unet':.25,'new_deeplab':.75},
        'hybrid_25':{'old_unet':.1875,'old_deeplab':.5625,'new_unet':.0625,'new_deeplab':.1875},
        'hybrid_50':{'old_unet':.125,'old_deeplab':.375,'new_unet':.125,'new_deeplab':.375},
        'hybrid_75':{'old_unet':.0625,'old_deeplab':.1875,'new_unet':.1875,'new_deeplab':.5625},
        'deeplab_focus':{'old_unet':.25,'old_deeplab':.20,'new_deeplab':.55},
    }
else:
    MODES={'old_512':{'old_unet':.25,'old_deeplab':.75},
           'old_unet':{'old_unet':1.},'old_deeplab':{'old_deeplab':1.}}
THRESHOLDS=np.array([.30,.35,.40,.45,.50,.55,.60,.65,.70],dtype=np.float32)
MIN_AREAS=np.array([0.,.001,.003,.0075,.015,.03],dtype=np.float32)
mode_names=list(MODES)
NV=len(val_ds); NC=len(TRAINABLE)
PA=np.zeros((len(MODES),len(THRESHOLDS),NV,NC),dtype=np.int32)
IP=np.zeros_like(PA)
GA=np.zeros((NV,NC),dtype=np.int32)
VALID_AREAS=np.zeros(NV,dtype=np.int32)

@torch.inference_mode()
def all_model_probs(x):
    return {tag:infer_probs(model,x,flip=USE_TTA) for tag,model in models.items()}

def blended(probs,mode):
    result=None
    for tag,w in MODES[mode].items():
        part=probs[tag]*w
        result=part if result is None else result+part
    return result

ix=0
for x,y,geom in tqdm(val_loader,desc='V2: калибровка 512px на VAL'):
    x=x.to(DEVICE);y=y.to(DEVICE)
    pr=all_model_probs(x)
    b=len(x)
    valid=torch.zeros((b,1,SIZE,SIZE),device=DEVICE,dtype=torch.bool)
    for j in range(b):
        x0,y0,nw,nh=[int(v) for v in geom[j][:4]]
        valid[j,:,y0:y0+nh,x0:x0+nw]=True
        VALID_AREAS[ix+j]=nw*nh
    truth=(y[:,None]==torch.tensor([CID[c] for c in TRAINABLE],device=DEVICE)[None,:,None,None]) & valid
    GA[ix:ix+b]=truth.sum((-1,-2)).cpu().numpy()
    for mi,mode in enumerate(mode_names):
        proba=blended(pr,mode)[:,1:]
        for ti,thr in enumerate(THRESHOLDS):
            binary=(proba>=float(thr))&valid
            PA[mi,ti,ix:ix+b]=binary.sum((-1,-2)).cpu().numpy()
            IP[mi,ti,ix:ix+b]=(binary & truth).sum((-1,-2)).cpu().numpy()
    ix+=b
    del x,y,pr,truth
assert ix==NV

def dice_counts(p,i,g):
    den=p+g
    return np.where(den==0,1.,2.*i/np.maximum(1,den))

calibrations=[]
for mi,mode in enumerate(mode_names):
    per_class={};scores=[]
    for ci,c in enumerate(TRAINABLE):
        best=(-1.,.5,0.)
        for ti,thr in enumerate(THRESHOLDS):
            area=PA[mi,ti,:,ci]
            for min_ratio in MIN_AREAS:
                enabled=(area>0)&(area >= np.ceil(VALID_AREAS*min_ratio))
                pp=np.where(enabled,area,0)
                ii=np.where(enabled,IP[mi,ti,:,ci],0)
                s=float(dice_counts(pp,ii,GA[:,ci]).mean())
                if s>best[0]+1e-9: best=(s,float(thr),float(min_ratio))
        # Не переобучаем калибровку очень редких классов на нескольких положительных примерах.
        num_positives=int((GA[:,ci]>0).sum())
        if num_positives<10:
            thr=.65; min_ratio=.02
            ti=int(np.argmin(abs(THRESHOLDS-thr)))
            area=PA[mi,ti,:,ci]
            enabled=(area>0)&(area >= np.ceil(VALID_AREAS*min_ratio))
            pp=np.where(enabled,area,0);ii=np.where(enabled,IP[mi,ti,:,ci],0)
            best=(float(dice_counts(pp,ii,GA[:,ci]).mean()),thr,min_ratio)
        scores.append(best[0]);per_class[str(c)]={'dice':best[0],'threshold':best[1],
                                                 'min_area':best[2],'positives':num_positives}
    macro=(sum(scores)+1.)/len(SCORED)  # класс 11 в train/val отсутствует и всегда пуст
    calibrations.append({'mode':mode,'val_macro_dice':macro,'params':per_class})
calibrations.sort(key=lambda d:d['val_macro_dice'],reverse=True)
BEST=calibrations[0]
(OUT/'v2_best_calibration.json').write_text(json.dumps(BEST,ensure_ascii=False,indent=2),encoding='utf-8')
pd.DataFrame([{'mode':r['mode'],'val_macro_dice':r['val_macro_dice']} for r in calibrations]).to_csv(OUT/'v2_validation_modes.csv',index=False)
pd.DataFrame([{'class':c,'name':CLASS_NAMES[c],**BEST['params'][str(c)]} for c in TRAINABLE]).to_csv(OUT/'v2_per_class_scores.csv',index=False)
print('✓ V2 BEST:',BEST['mode'],'| Validation Dice:',round(BEST['val_macro_dice'],5))
display(pd.DataFrame([{'mode':r['mode'],'val_macro_dice':r['val_macro_dice']} for r in calibrations]))
display(pd.DataFrame([{'class':CLASS_NAMES[c],**BEST['params'][str(c)]} for c in TRAINABLE]))
print('Предупреждение: 0.90147 V1.1 рассчитано в 384px, напрямую не сравнивайте со значением в 512px.')

# ===== CODE CELL 14 =====
PALETTE=np.array([[0,0,0],[80,147,232],[244,148,80],[199,119,210],[80,181,159],
                  [235,192,74],[180,143,100],[126,165,223],[240,115,114],[113,197,111],
                  [190,95,186],[208,164,88]],dtype=np.uint8)

@torch.inference_mode()
def mask_from_probs(prob,geom,params):
    x0,y0,nw,nh=[int(v) for v in geom[:4]]
    index_map=np.zeros((SIZE,SIZE),dtype=np.uint8)
    best_conf=np.zeros((SIZE,SIZE),dtype=np.float32)
    for c in TRAINABLE:
        ix=CID[c]
        block=prob[ix,y0:y0+nh,x0:x0+nw]
        cfg=params[str(c)]
        fg=block>=cfg['threshold']
        if float(fg.mean())<cfg['min_area']: continue
        update=fg & (block>best_conf[y0:y0+nh,x0:x0+nw])
        patch=index_map[y0:y0+nh,x0:x0+nw];patch[update]=ix
        confpatch=best_conf[y0:y0+nh,x0:x0+nw];confpatch[update]=block[update]
    return index_map

chosen=[]
for cls in (15,4,12,8,9,13):
    ids=[i for i,r in enumerate(val_rec) if str(cls) in r['classes']]
    if ids:
        ix=ids[0]
        if ix not in chosen:chosen.append(ix)
for ix in range(len(val_rec)):
    if len(chosen)>=6:break
    if ix not in chosen:chosen.append(ix)
fig,axs=plt.subplots(len(chosen),4,figsize=(15,3.6*len(chosen)),squeeze=False)
for row,idx in enumerate(chosen):
    x,y,geom=val_ds[idx]
    with torch.inference_mode():
        p=all_model_probs(x[None].to(DEVICE))
        a=blended(p,'old_512')[0].cpu().numpy()
        b=blended(p,BEST['mode'])[0].cpu().numpy()
    old=mask_from_probs(a,geom,CALIB_MAP['old_512']['params'])
    new=mask_from_probs(b,geom,BEST['params'])
    rgb=(x.permute(1,2,0).numpy()*STD+MEAN).clip(0,1)
    axs[row,0].imshow(rgb);axs[row,0].set_title('Картина (val)')
    axs[row,1].imshow(PALETTE[y.numpy()]);axs[row,1].set_title('Авторазметка train')
    for col,mask,title in [(2,old,'V1.1 → 512px'),(3,new,'V2: '+BEST['mode'])]:
        axs[row,col].imshow(rgb)
        overlay=np.ma.masked_where(mask==0,mask)
        axs[row,col].imshow(overlay,cmap='tab20',vmin=0,vmax=19,alpha=.48)
        axs[row,col].set_title(title)
    for ax in axs[row]:ax.axis('off')
fig.tight_layout()
fig.savefig(OUT/'v2_validation_preview.png',dpi=115,bbox_inches='tight')
plt.show();plt.close(fig)
print('✓ Визуальное сравнение сохранено: v2_validation_preview.png')

# ===== CODE CELL 16 =====
def rle_encode(mask):
    flat=np.asarray(mask,dtype=np.uint8).reshape(-1,order='F')
    a=np.r_[np.uint8(0),flat,np.uint8(0)]
    starts=np.where(a[1:]!=a[:-1])[0]+1
    starts[1::2]-=starts[::2]
    return ' '.join(map(str,starts)) if len(starts) else '-'

def rle_decode(value,shape):
    if value in ('-',''):return np.zeros(shape,dtype=np.uint8)
    runs=np.fromstring(value,sep=' ',dtype=np.int64)
    assert len(runs)%2==0
    flat=np.zeros(shape[0]*shape[1],dtype=np.uint8)
    for start,length in zip(runs[::2]-1,runs[1::2]):
        assert start>=0 and length>=1 and start+length<=len(flat)
        flat[start:start+length]=1
    return flat.reshape(shape,order='F')

example=np.array([[1,0,1],[1,1,0]],dtype=np.uint8)
assert rle_encode(example)=='1 2 4 2'
assert np.array_equal(example,rle_decode(rle_encode(example),example.shape))
assert rle_encode(np.zeros((2,5),dtype=np.uint8))=='-'

# Подсчёт результата с контрольной калибровкой отдельного mode, если он не победил.
CALIB_MAP={r['mode']:r for r in calibrations}
EXPORT_MODES=list(dict.fromkeys([BEST['mode'],'old_512']+(['new_512'] if RUN_FINETUNE else [])))
TEST_LOADER=DataLoader(test_ds,batch_size=VAL_BATCH,shuffle=False,num_workers=WORKERS,
                       pin_memory=True,persistent_workers=WORKERS>0)
results={mode:[] for mode in EXPORT_MODES}
for x,inds,geoms in tqdm(TEST_LOADER,desc='V2: предсказания TEST и RLE'):
    x=x.to(DEVICE)
    with torch.inference_mode():
        probs=all_model_probs(x)
        pred={mode:blended(probs,mode).float().cpu().numpy() for mode in EXPORT_MODES}
    for j,k in enumerate(inds.tolist()):
        path=test_paths[k]
        im_id=path.relative_to(TEST_DIR).with_suffix('').as_posix()
        x0,y0,nw,nh,w,h=[int(v) for v in geoms[j]]
        for mode in EXPORT_MODES:
            calibration=CALIB_MAP[mode]
            for c in SCORED:
                if c==11:encoded='-'
                else:
                    p=pred[mode][j,CID[c],y0:y0+nh,x0:x0+nw]
                    p=cv2.resize(p,(w,h),interpolation=cv2.INTER_LINEAR)
                    conf=calibration['params'][str(c)]
                    mask=(p>=conf['threshold']).astype(np.uint8)
                    if float(mask.mean())<conf['min_area']:mask[:]=0
                    encoded=rle_encode(mask)
                results[mode].append((f'{im_id}_{c}',encoded))
    del probs,pred

expected={p.relative_to(TEST_DIR).with_suffix('').as_posix()+'_'+str(c)
          for p in test_paths for c in SCORED}
for mode,rows in results.items():
    df=pd.DataFrame(rows,columns=['Id','EncodedPixel'])
    assert len(df)==8616 and df.Id.is_unique and set(df.Id)==expected
    assert df.EncodedPixel.notna().all() and not (df.EncodedPixel=='').any()
    out_path=OUT/f'submission_v2_{mode}.csv'
    df.to_csv(out_path,index=False)
    print('✓',out_path.name,'| непустых:',int((df.EncodedPixel!='-').sum()))
    if mode==BEST['mode']:
        df.to_csv(OUT/'submission.csv',index=False)

# Если есть оригинальный submission V1.1, сохраним без изменений и сравним маски по Id.
old_submission=OLD_OUTPUT/'submission.csv'
if old_submission.is_file():
    ref=pd.read_csv(old_submission,dtype=str,keep_default_na=False)
    assert len(ref)==8616 and set(ref.Id)==expected and list(ref.columns)==['Id','EncodedPixel']
    ref.to_csv(OUT/'submission_v1_1_original.csv',index=False)
    latest=pd.read_csv(OUT/'submission.csv',dtype=str,keep_default_na=False)
    comp=latest.merge(ref,on='Id',suffixes=('_new','_old'),validate='one_to_one')
    diff=comp[comp.EncodedPixel_new!=comp.EncodedPixel_old]
    diff[['Id','EncodedPixel_old','EncodedPixel_new']].to_csv(OUT/'v2_changed_rle.csv',index=False)
    print('✓ Неизменённый V1.1 submission скопирован. Изменились маски:',len(diff),'из',len(comp))

print('ГОТОВО: /kaggle/working/submission.csv')
print('Размер:',(OUT/'submission.csv').stat().st_size,'байт')

# ===== CODE CELL 18 =====
metadata={
 'competition':'Art segmentation (dirty train)','train':5677,'val_count':len(val_rec),'test':718,
 'public_v1_1':0.88402,'v1_1_val_384':0.9014687666266729,
 'v2_val_512':BEST['val_macro_dice'],'selected_mode':BEST['mode'],
 'old_checkpoint_dir':str(OLD_CKPT_DIR),
 'finetuning_enabled':RUN_FINETUNE,'size':SIZE,'batch_size':BATCH_SIZE,
 'epochs_max':{'deeplab':EPOCHS_DEEPLAB,'unet':EPOCHS_UNET},
 'uses_test_labels':False,'external_training_data':False,
 'class11_train_positive_samples':0,
 'image_preprocessing':'letterbox, exclusion of padded pixels in validation',
 'assistance':'ChatGPT helped inspect files, design code and experiments; GPU training performed in Kaggle',
}
(OUT/'v2_run_metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
report=f"""# Art Segmentation — V2

## Источники
- 5677 train JPG + 5677 автоматически размеченных PNG; 718 test JPG. Без ручной разметки test.
- Train/val разбиение взято из предыдущей V1.1 или воспроизведено с тем же seed 2026.
- V1.1 checkpoint: U-Net/ResNet34 + DeepLabV3+/ResNet50 (предобученные ImageNet-энкодеры).

## Эксперимент V2
- Дообучение существующих весов на 512×512 (включено: {RUN_FINETUNE}).
- Аугментации train, классовый sampler, CE+SoftDice, AMP, gradient accumulation, early stopping.
- Отбор checkpoint только на val; затем подбор ансамбля, порога и min-area только на val.
- Для калибровки исключена искусственная область letterbox. Класс 11 не представлен в train.

## Метрики
- V1.1 Public Dice (официально): **0.88402**.
- V1.1 локальная approx. валидация 384: **0.90147**.
- V2 локальная approx. валидация 512: **{BEST['val_macro_dice']:.5f}**.
- Выбран режим: **{BEST['mode']}**.
- Сравнивать эти две локальные оценки напрямую нельзя из-за отличий в геометрии оценки.
- Официальный V2 Public Dice: **вписать после отправки**.

## Формат и правила
- submission.csv: `Id,EncodedPixel`, 8616 строк, Fortran-order 1-based RLE, '-' для пустых классов.
- Ни одна картинка test не использовалась в обучении или ручном исправлении.
- Внешние данные не добавлялись. В коде раскрыто использование ИИ-помощника ChatGPT.
- Используются предобученные энкодеры → бонус за модель полностью с нуля не заявляется.

## Воспроизведение
- В Kaggle подключить два Input: приватный dataset `art-segmentation-source` + успешный Notebook Output V1.1.
- Включить GPU; импортировать этот Notebook и выполнить Save Version → Save & Run All.
- Получить `submission.csv`, `v2_validation_modes.csv`, `v2_best_calibration.json`, `v2_run_metadata.json`, новые веса и историю обучения.
"""
(OUT/'v2_report.md').write_text(report,encoding='utf-8')
print('Сформирован отчёт:',OUT/'v2_report.md')
for p in sorted(OUT.iterdir()):
    if p.is_file() and (p.name.startswith(('v2_','submission')) or p.name=='submission.csv'):
        print(p.name,round(p.stat().st_size/1024), 'КБ')
