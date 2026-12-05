"""Lightweight offline checks of notebook logic on original uploaded ZIP; no GPU required."""
from pathlib import Path
import ast, json, zipfile, io
import numpy as np, cv2
from PIL import Image
import pandas as pd

NOTEBOOK = Path(__file__).parent/'ART_SEG_V2_1_VERIFIED_KAGGLE.ipynb'
nb=json.loads(NOTEBOOK.read_text(encoding='utf-8'))
sources=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
for source in sources:
    ast.parse(source)
print('PASS: All Python cells parse')

# isolate actual notebook function bodies rather than rewrite them
symbols={}
for name in ['letterbox','rle_encode','rle_decode','dice_counts']:
    node=None
    for source in sources:
        mod=ast.parse(source)
        for item in mod.body:
            if isinstance(item,(ast.FunctionDef, ast.AsyncFunctionDef)) and item.name==name:
                node=item
                break
        if node is not None:break
    assert node, name
    symbols[name]=node
LUT=np.zeros(65536,dtype=np.uint8)
for i,c in enumerate([0,3,4,5,8,9,10,12,13,15,16,17]): LUT[c]=i
ns={'np':np,'cv2':cv2,'LUT':LUT,'SIZE':512}
mod=ast.Module(body=list(symbols.values()),type_ignores=[])
exec(compile(ast.fix_missing_locations(mod),'<from notebook>','exec'),ns)
letterbox=ns['letterbox'];encode=ns['rle_encode'];decode=ns['rle_decode']
mask=np.array([[1,0,1],[1,1,0]],dtype=np.uint8)
assert encode(mask)=='1 2 4 2'
assert np.array_equal(decode(encode(mask),mask.shape),mask)
assert encode(np.zeros_like(mask))=='-'
print('PASS: RLE order, 1-based positions, empty sentinel')

source_zip=Path('/mnt/data/art-segmentation.zip')
if source_zip.is_file():
    with zipfile.ZipFile(source_zip) as z:
        jpg_names=[n for n in z.namelist() if n.startswith('train/') and n.endswith('.jpg')]
        assert len(jpg_names)==5677
        for name in jpg_names[:12]:
            mask_path='train_labels/'+name[6:-4]+'.png'
            image=np.array(Image.open(io.BytesIO(z.read(name))).convert('RGB'))
            target=np.array(Image.open(io.BytesIO(z.read(mask_path))))
            scaled,masked,geom=letterbox(image,target,size=512)
            x0,y0,nw,nh,w,h=geom
            assert scaled.shape==(512,512,3) and masked.shape==(512,512)
            assert (w,h)==(image.shape[1],image.shape[0])
            assert x0>=0 and y0>=0 and x0+nw<=512 and y0+nh<=512
            assert set(np.unique(masked))<=set(range(12))
            assert (masked[:y0]==0).all()
        print('PASS: 12 real image/mask pairs letterbox correctly with mask class IDs')

csvfile=Path('/mnt/data/submission(2).csv')
if csvfile.is_file():
    submit=pd.read_csv(csvfile,dtype=str,keep_default_na=False)
    assert submit.shape==(8616,2) and submit.columns.tolist()==['Id','EncodedPixel']
    assert submit['Id'].is_unique and not submit['EncodedPixel'].eq('').any()
    print('PASS: Uploaded V1.1 CSV has correct 8616-row schema')
print('ALL STATIC TESTS PASSED')
