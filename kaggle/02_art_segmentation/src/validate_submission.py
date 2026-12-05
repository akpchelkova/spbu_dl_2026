"""Validate Kaggle art segmentation submission against original ZIP.
Run: python validate_submission.py submission.csv art-segmentation.zip
"""
from pathlib import Path
from collections import Counter
import csv, io, sys, zipfile
from PIL import Image

CLASSES=[3,4,5,8,9,10,11,12,13,15,16,17]

def main(csv_path,zip_path):
    with zipfile.ZipFile(zip_path) as z:
        images={n.removeprefix('test/').removesuffix('.jpg'):(n,Image.open(io.BytesIO(z.read(n))).size)
                for n in z.namelist() if n.startswith('test/') and n.endswith('.jpg')}
    assert len(images)==718,len(images)
    expected={f'{p}_{c}' for p in images for c in CLASSES}
    with open(csv_path,encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f)
        assert reader.fieldnames==['Id','EncodedPixel'],reader.fieldnames
        rows=list(reader)
    assert len(rows)==8616,len(rows)
    ids=[r['Id'] for r in rows]
    assert len(ids)==len(set(ids)), 'Duplicate Id'
    assert set(ids)==expected, f'Missing={len(expected-set(ids))}, extra={len(set(ids)-expected)}'
    for i,row in enumerate(rows):
        s=row['EncodedPixel']
        assert isinstance(s,str) and bool(s),f'Empty encoded pixel at row {i}'
        if s=='-':continue
        arr=s.split()
        assert len(arr)%2==0 and len(arr)>0,f'Invalid run count row {i}'
        nums=list(map(int,arr))
        starts=nums[::2];lengths=nums[1::2]
        assert all(a>=1 for a in starts) and all(a>0 for a in lengths),i
        base=row['Id'].rsplit('_',1)[0]
        w,h=images[base][1]
        assert all(a+b-1 <= w*h for a,b in zip(starts,lengths)),f'RLE OOB at row {i}'
        assert all(starts[j]+lengths[j] <= starts[j+1] for j in range(len(starts)-1)),f'Overlapping runs {i}'
    print(f'OK: {len(images)} test images, {len(rows)} unique rows, exact Id matches, valid RLE.')

if __name__=='__main__':
    if len(sys.argv)!=3: raise SystemExit('python validate_submission.py submission.csv art-segmentation.zip')
    main(sys.argv[1],sys.argv[2])
