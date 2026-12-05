# === CELL 1 ===
# 1. Installation + exact format checks (independent of earlier notebooks)
import os, sys, json, zipfile, gc, math, time, subprocess, importlib.metadata, random
from pathlib import Path, PurePosixPath
from collections import Counter

import torch
if not torch.cuda.is_available():
    raise RuntimeError('GPU is not active. Settings -> Accelerator -> GPU T4 x2. TPU is not supported.')
try:
    ver=importlib.metadata.version('segmentation-models-pytorch')
except importlib.metadata.PackageNotFoundError:
    ver=None
if ver!='0.5.0':
    subprocess.check_call([sys.executable,'-m','pip','install','-q','segmentation-models-pytorch==0.5.0'])
import segmentation_models_pytorch as smp
import numpy as np, pandas as pd, cv2
from PIL import Image
from tqdm.auto import tqdm
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from IPython.display import display, FileLink

assert smp.__version__=='0.5.0'
DEVICE=torch.device('cuda:0')
SIZE=512
CAL_SIZE=256 # faster calibration, no change to 512px test masks
BATCH=2
SCORED=[3,4,5,8,9,10,11,12,13,15,16,17]
TRAINABLE=[3,4,5,8,9,10,12,13,15,16,17]
CLASSES=[0]+TRAINABLE
CID={int(c):i for i,c in enumerate(CLASSES)}
NAMES={3:'bird',4:'boat',5:'bottle',8:'cat',9:'chair',10:'cow',11:'dining table',12:'dog',13:'horse',15:'person',16:'potted plant',17:'sheep'}
MEAN=np.array([.485,.456,.406],dtype=np.float32)
STD=np.array([.229,.224,.225],dtype=np.float32)
OUTPUT=Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()
OUTPUT.mkdir(parents=True,exist_ok=True)
cv2.setNumThreads(0)
random.seed(2026)
np.random.seed(2026)
torch.manual_seed(2026)


def rle_encode(mask):
    flat=np.asarray(mask,dtype=np.uint8).reshape(-1,order='F')
    a=np.r_[np.uint8(0),flat,np.uint8(0)]
    change=np.where(a[1:]!=a[:-1])[0]+1
    change[1::2]-=change[::2]
    return ' '.join(map(str,change)) if len(change) else '-'

def rle_decode(value,shape):
    if value in ('','-'):return np.zeros(shape,dtype=np.uint8)
    nums=np.fromstring(value,sep=' ',dtype=np.int64)
    assert len(nums)>0 and len(nums)%2==0
    flat=np.zeros(shape[0]*shape[1],dtype=np.uint8)
    for start,length in zip(nums[::2]-1,nums[1::2]):
        assert 0<=start and 0<length and start+length<=flat.size
        flat[start:start+length]=1
    return flat.reshape(shape,order='F')

for sample in [np.ones((20,10),np.uint8),np.zeros((2,5),np.uint8),np.array([[1,0,1],[1,1,0]],np.uint8)]:
    assert np.array_equal(sample,rle_decode(rle_encode(sample),sample.shape))
assert rle_encode(np.ones((20,10),np.uint8))=='1 200'
print('✓ GPU:',torch.cuda.get_device_name(0),'| PyTorch:',torch.__version__,'| SMP:',smp.__version__)
print('✓ RLE: column-major + 1-based + dash for empty masks')

# === CELL 2 ===
# 2. Find original data, old 384px and new 512px checkpoints, and exact old split.
INPUT=Path('/kaggle/input')
assert INPUT.is_dir(), 'Use this notebook on Kaggle and attach Input datasets.'

def find_data():
    dirs=[p.parent for p in INPUT.rglob('train_labels') if p.is_dir() and (p.parent/'train').is_dir() and (p.parent/'test').is_dir()]
    if dirs:return sorted(dirs,key=str)[0]
    zips=[p for p in INPUT.rglob('*.zip') if 'art-segmentation' in p.name.lower()]
    if not zips:raise FileNotFoundError('Add Input -> Dataset art-segmentation-source')
    target=Path('/kaggle/temp/artseg_v4_extract')
    target.mkdir(parents=True,exist_ok=True)
    archive=sorted(zips,key=lambda p:len(str(p)))[0]
    print('Extract dataset:',archive)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            pp=PurePosixPath(name)
            if pp.is_absolute() or '..' in pp.parts:raise ValueError('Unsafe ZIP entry '+name)
        z.extractall(target)
    dirs=[p.parent for p in target.rglob('train_labels') if (p.parent/'train').is_dir() and (p.parent/'test').is_dir()]
    if not dirs:raise FileNotFoundError('train/train_labels/test missing in ZIP')
    return sorted(dirs,key=str)[0]

ROOT=find_data()
TRAIN_DIR=ROOT/'train';LABEL_DIR=ROOT/'train_labels';TEST_DIR=ROOT/'test'
train_paths=sorted(TRAIN_DIR.rglob('*.jpg'))
test_paths=sorted(TEST_DIR.rglob('*.jpg'))
assert len(train_paths)==5677 and len(test_paths)==718, (len(train_paths),len(test_paths))

old_candidates=[p.parent for p in INPUT.rglob('unet_resnet34.pt') if (p.parent/'deeplab_resnet50.pt').is_file()]
if not old_candidates:
    raise FileNotFoundError('Add Input -> Notebook Output -> successful V1.1 (Art Segmentation V2) with checkpoints/*.pt')
old_candidates.sort(key=lambda p:((p.parent/'split_manifest.json').is_file(),str(p)),reverse=True)
OLD_DIR=old_candidates[0];OLD_ROOT=OLD_DIR.parent

new_candidates=[p for p in INPUT.rglob('v2_checkpoints') if p.is_dir() and (p/'unet_512.pt').is_file() and (p/'deeplab_512.pt').is_file()]
if not new_candidates:
    raise FileNotFoundError('Add Input -> Notebook Output -> failed GPU V3 with v2_checkpoints/unet_512.pt and deeplab_512.pt')
new_candidates.sort(key=lambda p:((p.parent/'v2_best_calibration.json').is_file(),str(p)),reverse=True)
NEW_DIR=new_candidates[0];NEW_ROOT=NEW_DIR.parent
CHECKPOINTS={
 'old_unet':OLD_DIR/'unet_resnet34.pt',
 'old_deeplab':OLD_DIR/'deeplab_resnet50.pt',
 'new_unet':NEW_DIR/'unet_512.pt',
 'new_deeplab':NEW_DIR/'deeplab_512.pt',
}
manifest_file=OLD_ROOT/'split_manifest.json'
if not manifest_file.is_file(): manifest_file=NEW_ROOT/'v2_split_manifest.json'
if not manifest_file.is_file():
    raise FileNotFoundError('Need exact validation split: split_manifest.json (V1.1) or v2_split_manifest.json (V3)')
manifest=json.loads(manifest_file.read_text(encoding='utf-8'))
val_rel=manifest['val']
assert len(val_rel)==852 and len(set(val_rel))==852
assert not(set(manifest['train']) & set(val_rel)), 'Leakage in split!'
assert all((TRAIN_DIR/rel).is_file() and (LABEL_DIR/Path(rel).with_suffix('.png')).is_file() for rel in val_rel)

raw_calib_file=NEW_ROOT/'v2_best_calibration.json'
assert raw_calib_file.is_file(), 'Need V3 v2_best_calibration.json; it was saved before the preview error.'
RAW_CALIB=json.loads(raw_calib_file.read_text(encoding='utf-8'))
assert RAW_CALIB['mode']=='hybrid_75'
BASE_PARAMS={str(c):{'threshold':float(RAW_CALIB['params'][str(c)]['threshold']),
                      'min_area':float(RAW_CALIB['params'][str(c)]['min_area'])} for c in TRAINABLE}

print('✓ Dataset:',ROOT,'| train',len(train_paths),'| test',len(test_paths))
print('✓ Old checkpoints:',OLD_DIR)
print('✓ New checkpoints:',NEW_DIR)
print('✓ Validation:',len(val_rel),'exactly from',manifest_file)
print('✓ Base calibration:',raw_calib_file,'| mode',RAW_CALIB['mode'])
print('✓ No test masks or test labels accessed')

# === CELL 3 ===
# 3. Data loaders, network weights, one real GPU inference smoke-test.
LUT=np.zeros(65536,dtype=np.uint8)
for cls,idx in CID.items():LUT[cls]=idx

def letterbox(image,mask=None):
    h,w=image.shape[:2]
    scale=min(SIZE/w,SIZE/h)
    nw=max(1,int(round(w*scale)));nh=max(1,int(round(h*scale)))
    x0=(SIZE-nw)//2;y0=(SIZE-nh)//2
    rs=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    pad=np.full((SIZE,SIZE,3),114,dtype=np.uint8)
    pad[y0:y0+nh,x0:x0+nw]=rs
    geom=(x0,y0,nw,nh,w,h)
    if mask is None:return pad,geom
    mr=cv2.resize(mask,(nw,nh),interpolation=cv2.INTER_NEAREST)
    target=np.zeros((SIZE,SIZE),dtype=np.uint8)
    target[y0:y0+nh,x0:x0+nw]=LUT[np.clip(mr.astype(np.int64),0,65535)]
    return pad,target,geom

class ArtSet(Dataset):
    def __init__(self,mode):self.mode=mode
    def __len__(self):return len(val_rel) if self.mode=='val' else len(test_paths)
    def __getitem__(self,idx):
        if self.mode=='val':
            rel=val_rel[idx]
            image=np.asarray(Image.open(TRAIN_DIR/rel).convert('RGB'))
            label=np.asarray(Image.open(LABEL_DIR/Path(rel).with_suffix('.png')))
            image,label,geom=letterbox(image,label)
            yt=torch.from_numpy(label.astype(np.int64))
        else:
            image=np.asarray(Image.open(test_paths[idx]).convert('RGB'))
            image,geom=letterbox(image)
            yt=torch.tensor(-1,dtype=torch.int64)
        x=((image.astype(np.float32)/255.-MEAN)/STD).transpose(2,0,1).copy()
        return torch.from_numpy(x),yt,torch.tensor(geom,dtype=torch.int32),idx

val_loader=DataLoader(ArtSet('val'),batch_size=BATCH,shuffle=False,num_workers=0,pin_memory=True)
test_loader=DataLoader(ArtSet('test'),batch_size=BATCH,shuffle=False,num_workers=0,pin_memory=True)

def create_model(arch,encoder):
    settings=dict(encoder_name=encoder,encoder_weights=None,in_channels=3,classes=len(CLASSES))
    if arch=='unet':return smp.Unet(**settings)
    if arch=='deeplab':return smp.DeepLabV3Plus(**settings)
    raise ValueError(f'Unsupported architecture: {arch}')

models={}
for tag,path in CHECKPOINTS.items():
    ck=torch.load(path,map_location='cpu',weights_only=False)
    assert ck['classes']==CLASSES, (tag,ck['classes'])
    expected=('unet','resnet34') if 'unet' in tag else ('deeplab','resnet50')
    assert (ck['arch'],ck['encoder'])==expected,(tag,ck['arch'],ck['encoder'])
    m=create_model(*expected)
    m.load_state_dict(ck['model_state'],strict=True)
    models[tag]=m.to(DEVICE).eval()
    del m,ck
    print('✓ Loaded',tag,path.name)

gc.collect()
MODE_WEIGHTS={
 'hybrid_75':{'old_unet':.0625,'old_deeplab':.1875,'new_unet':.1875,'new_deeplab':.5625},
 'hybrid_50':{'old_unet':.125,'old_deeplab':.375,'new_unet':.125,'new_deeplab':.375},
 'old_512':{'old_unet':.25,'old_deeplab':.75},
 'new_512':{'new_unet':.25,'new_deeplab':.75},
 'deeplab_focus':{'old_unet':.25,'old_deeplab':.20,'new_deeplab':.55},
 'new_deeplab':{'new_deeplab':1.},
}

@torch.inference_mode()
def get_probs(batch):
    ans={}
    for name,m in models.items():
        with torch.autocast(device_type='cuda',enabled=True):
            a=m(batch)
            b=m(torch.flip(batch,dims=[3]))
            logits=(a+torch.flip(b,dims=[3]))*.5
        ans[name]=logits.float().softmax(dim=1)
    return ans

def blend(raw,mode):
    result=None
    for tag,w in MODE_WEIGHTS[mode].items():
        current=raw[tag]*w
        result=current if result is None else result+current
    return result

xx,yy,gg,ii=next(iter(val_loader))
with torch.inference_mode():
    smoke=get_probs(xx.to(DEVICE))
    assert all(v.shape==(len(xx),len(CLASSES),SIZE,SIZE) and torch.isfinite(v).all().item() for v in smoke.values())
    bs=blend(smoke,'hybrid_75')
    assert bs.shape==(len(xx),len(CLASSES),SIZE,SIZE)
print('✓ GPU smoke test of ALL FOUR trained networks: OK')
del smoke,xx,yy,gg,ii,bs
if torch.cuda.is_available():torch.cuda.empty_cache()

# === CELL 4 ===
# 4. Fast validation-based class-specific calibration. No learning/backpropagation.
# Important: 256px masks are used ONLY for fast validation statistics.
# RLE masks are produced at the ORIGINAL resolution after 512px inference.
MODE_LIST=list(MODE_WEIGHTS)
THRS=np.array([.20,.25,.30,.35,.40,.45,.50,.55,.60,.65,.70,.75,.80],dtype=np.float32)
AREAS=np.array([0.,.0005,.001,.003,.0075,.015,.03,.05],dtype=np.float32)
NVAL=len(val_rel);NC=len(TRAINABLE)
PA=np.zeros((len(MODE_LIST),len(THRS),NVAL,NC),dtype=np.int32)
IA=np.zeros_like(PA)
GA=np.zeros((NVAL,NC),dtype=np.int32)
VALID_AREAS=np.zeros(NVAL,dtype=np.int32)
idx=0
label_ids=torch.tensor([CID[c] for c in TRAINABLE],device=DEVICE)
thr_tensor=torch.tensor(THRS,device=DEVICE).view(-1,1,1,1,1)

for xs,ys,geoms,_ in tqdm(val_loader,desc='V4 validation: 852 images, no training'):
    batch=len(xs)
    x=xs.to(DEVICE,non_blocking=True)
    raw=get_probs(x)
    # Crop the letterbox margins from the evaluation.
    valid=torch.zeros((batch,1,SIZE,SIZE),dtype=torch.float32,device=DEVICE)
    for j in range(batch):
        x0,y0,nw,nh=[int(z) for z in geoms[j][:4]]
        valid[j,:,y0:y0+nh,x0:x0+nw]=1.
    valid_small=F.interpolate(valid,size=(CAL_SIZE,CAL_SIZE),mode='nearest').bool()
    ysmall=F.interpolate(ys.to(DEVICE)[:,None].float(),size=(CAL_SIZE,CAL_SIZE),mode='nearest').long()
    truth=(ysmall==label_ids.view(1,-1,1,1))&valid_small
    GA[idx:idx+batch]=truth.sum(dim=(-2,-1)).cpu().numpy()
    VALID_AREAS[idx:idx+batch]=valid_small.sum((-2,-1)).cpu().numpy().reshape(-1)
    for m_index,mode in enumerate(MODE_LIST):
        pr=blend(raw,mode)[:,1:]
        pr=F.interpolate(pr,size=(CAL_SIZE,CAL_SIZE),mode='bilinear',align_corners=False)
        pred=(pr.unsqueeze(0)>=thr_tensor)&valid_small.unsqueeze(0)
        PA[m_index,:,idx:idx+batch,:]=pred.sum((-2,-1)).cpu().numpy()
        IA[m_index,:,idx:idx+batch,:]=(pred&truth.unsqueeze(0)).sum((-2,-1)).cpu().numpy()
    idx+=batch
    del raw, x, pr, pred
assert idx==NVAL
np.savez_compressed(OUTPUT/'v4_val_stats.npz',pa=PA,ia=IA,ga=GA,valid=VALID_AREAS,thrs=THRS,areas=AREAS,modes=MODE_LIST)
print('✓ Saved validation counts BEFORE test prediction:', OUTPUT/'v4_val_stats.npz')

# Split only TRAIN validation data; test labels are never accessed.
rng=np.random.default_rng(20261204)
order=rng.permutation(NVAL)
fit_idx=np.sort(order[:int(.67*NVAL)])
check_idx=np.sort(order[int(.67*NVAL):])

def dice_for(midx,tidx,ci,ar,selected):
    p=PA[midx,tidx,selected,ci]
    inter=IA[midx,tidx,selected,ci]
    g=GA[selected,ci]
    enabled=(p>0)&(p>=np.ceil(VALID_AREAS[selected]*ar))
    p=np.where(enabled,p,0)
    inter=np.where(enabled,inter,0)
    return float(np.mean(np.where(p+g==0,1.,2.*inter/np.maximum(p+g,1))))

def nearest_thr(t):return int(np.argmin(np.abs(THRS-float(t))))

def baseline_score(ci,where):
    c=TRAINABLE[ci];conf=BASE_PARAMS[str(c)]
    return dice_for(MODE_LIST.index('hybrid_75'),nearest_thr(conf['threshold']),ci,conf['min_area'],where)

rows=[]
for ci,c in enumerate(TRAINABLE):
    base=BASE_PARAMS[str(c)]
    base_fit=baseline_score(ci,fit_idx);base_check=baseline_score(ci,check_idx)
    npositives=int((GA[:,ci]>0).sum())
    # Avoid tuning rare categories on just a handful of annotations.
    choice={'mode':'hybrid_75','threshold':base['threshold'],'min_area':base['min_area']}
    bestfit=base_fit
    alternative=None
    if npositives>=25:
        for mi,mode in enumerate(MODE_LIST):
            for ti,thr in enumerate(THRS):
                for area in AREAS:
                    fit_score=dice_for(mi,ti,ci,float(area),fit_idx)
                    # Favor fewer switches and small moves, to reduce overfitting to noisy labels.
                    penalty=(.0015 if mode!='hybrid_75' else 0.)
                    penalty+=.0006*abs(float(thr)-base['threshold'])/.05
                    penalty+=.0004*abs(float(area)-base['min_area'])/.0075
                    fitness=fit_score-penalty
                    if alternative is None or fitness>alternative['fitness']:
                        alternative={'mode':mode,'threshold':float(thr),'min_area':float(area),'fit':fit_score,'fitness':fitness,'mi':mi,'ti':ti}
        alt_check=dice_for(alternative['mi'],alternative['ti'],ci,alternative['min_area'],check_idx)
        # Do not replace rescue configuration if holdout validation fails to improve.
        if (alternative['fit']>base_fit+.0005) and (alt_check>base_check+.001):
            choice={k:alternative[k] for k in ('mode','threshold','min_area')}
            bestfit=alternative['fit']
    else:
        alt_check=None
    selected_check=dice_for(MODE_LIST.index(choice['mode']),nearest_thr(choice['threshold']),ci,choice['min_area'],check_idx)
    rows.append({'class':c,'name':NAMES[c],'positive_val':npositives,
        'rescue_mode':'hybrid_75','rescue_threshold':base['threshold'],'rescue_area':base['min_area'],
        'rescue_fit':base_fit,'rescue_check':base_check,
        'chosen_mode':choice['mode'],'chosen_threshold':choice['threshold'],'chosen_area':choice['min_area'],
        'chosen_fit':bestfit,'chosen_check':selected_check,'improvement_check':selected_check-base_check})

chosen=pd.DataFrame(rows)
chosen.to_csv(OUTPUT/'v4_per_class_decisions.csv',index=False)
PRIMARY_PLAN={str(int(r['class'])):{'mode':r['chosen_mode'],'threshold':float(r['chosen_threshold']),
                      'min_area':float(r['chosen_area'])} for r in rows}
BASE_PLAN={str(c):{'mode':'hybrid_75','threshold':BASE_PARAMS[str(c)]['threshold'],
                   'min_area':BASE_PARAMS[str(c)]['min_area']} for c in TRAINABLE}

mean_rescue_check=(1+chosen.rescue_check.sum())/12.
mean_smart_check=(1+chosen.chosen_check.sum())/12.
mean_rescue_full=(1+sum(baseline_score(ci,np.arange(NVAL)) for ci in range(NC)))/12.
summary={'validation_fit_documents':len(fit_idx),'validation_check_documents':len(check_idx),
         'baseline_check_dice_approx':float(mean_rescue_check),
         'candidate_check_dice_approx':float(mean_smart_check),
         'baseline_full_dice_approx':float(mean_rescue_full),
         'classes_switched':int(sum(x['mode']!='hybrid_75' or
                      abs(x['threshold']-BASE_PARAMS[str(c)]['threshold'])>1e-6 or
                      abs(x['min_area']-BASE_PARAMS[str(c)]['min_area'])>1e-6
                      for c,x in ((int(k),v) for k,v in PRIMARY_PLAN.items()))),
         'warning':'Approximate 256px validation on noisy auto-generated masks; not official Kaggle Dice. Holdout was consulted for conservative selection, so it is not a fully untouched benchmark.'}
(OUTPUT/'v4_selection_report.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
(OUTPUT/'v4_primary_plan.json').write_text(json.dumps(PRIMARY_PLAN,ensure_ascii=False,indent=2),encoding='utf-8')
print('✓ Base HOLDOUT approximate Dice:',round(mean_rescue_check,5))
print('✓ V4 smart HOLDOUT approximate Dice:',round(mean_smart_check,5))
print('✓ Selected class calibrations:',summary['classes_switched'])
display(chosen[['name','positive_val','rescue_check','chosen_check','chosen_mode','chosen_threshold','chosen_area']])
print('✓ Saved V4 calibration and report. Next: test inference.')

# === CELL 5 ===
# 5. Export 4 independent submission candidates, each exactly 8,616 valid rows.
# First candidate reproduces RESCUE. None of the following uses test annotations.

def make_plan_shift(plan,thr_shift=0.,area_mult=1.):
    result={}
    for key,conf in plan.items():
        new=dict(conf)
        # Change only sufficiently common/uncertain classes.
        if int(key) in (4,12,13,15):
            new['threshold']=float(np.clip(conf['threshold']+thr_shift,.15,.92))
            new['min_area']=float(max(0.,conf['min_area']*area_mult))
        result[key]=new
    return result

PLANS={
 'submission.csv': PRIMARY_PLAN,
 'submission_v4_rescue_reproduced.csv': BASE_PLAN,
 'submission_v4_sensitive.csv': make_plan_shift(PRIMARY_PLAN,thr_shift=-.05,area_mult=.70),
 'submission_v4_conservative.csv': make_plan_shift(PRIMARY_PLAN,thr_shift=.05,area_mult=1.30),
}
assert all(set(plan)==set(map(str,TRAINABLE)) for plan in PLANS.values())
needed_modes=sorted({opt['mode'] for plan in PLANS.values() for opt in plan.values()})
assert set(needed_modes).issubset(MODE_WEIGHTS)
print('Ensemble modes to compute:',needed_modes)

records={name:[] for name in PLANS}
expected={p.relative_to(TEST_DIR).with_suffix('').as_posix()+'_'+str(c) for p in test_paths for c in SCORED}

def output_rle(prob,geo,conf):
    x0,y0,nw,nh,w,h=map(int,geo)
    crop=prob[y0:y0+nh,x0:x0+nw]
    full=cv2.resize(crop,(w,h),interpolation=cv2.INTER_LINEAR)
    binary=(full>=conf['threshold']).astype(np.uint8)
    if binary.mean()<conf['min_area']:binary[:]=0
    return rle_encode(binary)

for xs,_,geoms,ids in tqdm(test_loader,desc='V4 TEST: four submissions, no training'):
    xs=xs.to(DEVICE,non_blocking=True)
    raw=get_probs(xs)
    mix={mode:blend(raw,mode).float().cpu().numpy() for mode in needed_modes}
    for j,idx in enumerate(ids.tolist()):
        stem=test_paths[idx].relative_to(TEST_DIR).with_suffix('').as_posix()
        geom=geoms[j].tolist()
        for cls in SCORED:
            key=f'{stem}_{cls}'
            if cls==11:
                for name in records:records[name].append((key,'-'))
                continue
            cache={}
            for name,plan in PLANS.items():
                conf=plan[str(cls)]
                pair=(conf['mode'],round(float(conf['threshold']),5),round(float(conf['min_area']),6))
                if pair not in cache:
                    probs=mix[conf['mode']][j,CID[cls]]
                    cache[pair]=output_rle(probs,geom,conf)
                records[name].append((key,cache[pair]))
    del raw,mix,xs


def write_verified(name,rows):
    frame=pd.DataFrame(rows,columns=['Id','EncodedPixel'])
    assert list(frame.columns)==['Id','EncodedPixel']
    assert len(frame)==8616 and frame.Id.is_unique and set(frame.Id)==expected
    assert frame.EncodedPixel.notna().all() and (~frame.EncodedPixel.eq('')).all()
    assert frame.EncodedPixel.map(lambda s:s=='-' or len(s.split())%2==0).all()
    assert frame.loc[frame.Id.str.endswith('_11'),'EncodedPixel'].eq('-').all()
    target=OUTPUT/name
    frame.to_csv(target,index=False)
    assert target.is_file() and target.stat().st_size>10000
    return {'filename':name,'rows':int(len(frame)),'nonempty':int(frame.EncodedPixel.ne('-').sum()),
            'bytes':int(target.stat().st_size)}

files=[]
for name,rows in records.items():
    files.append(write_verified(name,rows))
    print('✓',files[-1])
# Spot-check actual RLE decoding for the first 4 and last 4 images, every scored class.
for row in records['submission.csv'][:48]+records['submission.csv'][-48:]:
    id_,value=row
    stem=id_.rsplit('_',1)[0]
    img=TEST_DIR/(stem+'.jpg')
    assert img.is_file(),img
    if value!='-':
        with Image.open(img) as im: hw=(im.height,im.width)
        assert np.any(rle_decode(value,hw)),('Empty non-dash row',id_)
(OUTPUT/'v4_export_report.json').write_text(json.dumps(files,ensure_ascii=False,indent=2),encoding='utf-8')
print('✓ SUCCESS: /kaggle/working/submission.csv is ready!')
print('Baseline 0.89071 remains a separate already-submitted Kaggle result.')
display(FileLink(str(OUTPUT/'submission.csv')))

# === CELL 6 ===
# 6. Reproducibility report. Never prevent the main submission from being saved.
try:
    report=f"""# Art Segmentation V4 - final inference only

## Data and rules
- Original train has 5,677 images and noisy automatic masks; test has 718 images.
- 12 scored classes; class 11 dining table has no train masks and is always predicted empty.
- No test image was trained on or hand-labelled.
- No outside augmentation used. All weights come from earlier Kaggle V1.1 and GPU V3.
- Assistant helped write and debug code; model training happened in previous notebooks.

## Models
- U-Net, ResNet34 encoder: original V1.1 and GPU V3 fine-tuned 512px.
- DeepLabV3+, ResNet50 encoder: original V1.1 and GPU V3 fine-tuned 512px.
- Horizontal-flip test-time augmentation, 512px letterbox and per-class probability thresholds.
- This notebook does NO training. It performs val-only calibration and inference.

## Metrics and submissions
- Previous confirmed public Dice: 0.89071; prior 0.88402.
- Validation masks are noisy, so local scores are estimates, not official Kaggle scores.
- V4 quick-val reference (256px) RESCUE: {summary['baseline_full_dice_approx']:.5f}
- V4 check (part of validation) RESCUE: {summary['baseline_check_dice_approx']:.5f}
- V4 check (part of validation) selected: {summary['candidate_check_dice_approx']:.5f}
- Class decisions were selected using part of val and checked on another; this is not fully independent since check was consulted for safety.
- 4 exported CSV files; each has 8,616 rows, 2 columns, RLE column-major/1-based and dash for empty masks.

## Input connections for reproducibility
1) Dataset art-segmentation-source.
2) Successful Notebook Output V1.1 / Art Segmentation V2 (two old .pt models, split manifest).
3) Failed Notebook Output GPU V3 version #4 (two 512 .pt models, v2_best_calibration.json).

Choose GPU T4 x2, install segmentation-models-pytorch==0.5.0 if needed, Run All.
Main: submission.csv. Backup: submission_v4_rescue_reproduced.csv.
"""
    (OUTPUT/'v4_report.md').write_text(report,encoding='utf-8')
    print('✓ Reproducibility report saved:',OUTPUT/'v4_report.md')
except Exception as exc:
    print('Report warning (submission files already saved):',repr(exc))
