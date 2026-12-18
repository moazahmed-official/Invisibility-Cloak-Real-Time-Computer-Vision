import cv2, numpy as np, json, csv, sys
from pathlib import Path
from collections import deque
from PIL import Image, ImageDraw
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'01_Source_Code'))
IDS=[f'Video_{i:02d}' for i in range(1,21)]
META=ROOT/'settings.csv'
def rows():
    with META.open(encoding='utf-8-sig',newline='') as f: return {r['video']:r for r in csv.DictReader(f)}
def path(folder,name,ext): return ROOT/folder/(name+ext)
def folder_for(p):
    p.parent.mkdir(parents=True,exist_ok=True)
    return p
def save(p,a):
    folder_for(p)
    if not cv2.imwrite(str(p),a): raise RuntimeError(f'Cannot save {p}')
def video(name):
    p=path('videos',name,'.mp4'); c=cv2.VideoCapture(str(p))
    if not c.isOpened(): raise ValueError(f'Cannot open {p}')
    return c
def extract():
    indices={}
    for name in IDS:
        c=video(name)
        try:
            count=int(c.get(cv2.CAP_PROP_FRAME_COUNT)); target=count//2
            if count<1: raise ValueError(name+' has no frames')
            for i in range(target+1):
                ok,frame=c.read()
                if not ok: raise ValueError(name+' cannot read frame '+str(i))
            save(path('frames',name,'.png'),frame); indices[name]=target
        finally: c.release()
        print(name,'frame',target)
    (ROOT/'frame_indices.json').write_text(json.dumps(indices,indent=2))
def ground_truth():
    for name in IDS:
        d=json.loads(path('frames',name,'.json').read_text(encoding='utf-8'))
        frame=cv2.imread(str(path('frames',name,'.png')))
        h,w=frame.shape[:2]
        if (d['imageHeight'],d['imageWidth'])!=(h,w) or Path(d['imagePath']).name!=name+'.png': raise ValueError(name+' annotation mismatch')
        mask=Image.new('L',(w,h)); draw=ImageDraw.Draw(mask); n=0
        for s in d['shapes']:
            if s['label']=='cloth':
                if s['shape_type']!='polygon' or len(s['points'])<3: raise ValueError(name+' use Polygon')
                draw.polygon([tuple(p) for p in s['points']],fill=255); n+=1
        if not n: raise ValueError(name+' missing cloth label')
        mask.save(folder_for(path('ground_truth',name,'.png'))); print(name,'GT saved')
def predict():
    from Invisibility_Cloak import cloak_alpha
    indices=json.loads((ROOT/'frame_indices.json').read_text()); settings=rows()
    for name in IDS:
        hue=int(settings[name]['hue'])
        if not 0<=hue<=179: raise ValueError(name+' invalid hue')
        c=video(name); history=deque(maxlen=2)
        try:
            for i in range(indices[name]+1):
                ok,frame=c.read()
                if not ok: raise ValueError(name+' cannot read frame')
                alpha=cloak_alpha(frame,hue,history)
            original=cv2.imread(str(path('frames',name,'.png')))
            if not np.array_equal(original,frame): raise ValueError(name+' frame mismatch')
            save(path('predicted',name,'.png'),(alpha>=.5).astype(np.uint8)*255)
        finally: c.release()
        print(name,'prediction saved')
def evaluate():
    out=[]; settings=rows()
    for name in IDS:
        a=cv2.imread(str(path('ground_truth',name,'.png')),0); b=cv2.imread(str(path('predicted',name,'.png')),0)
        if a is None or b is None or a.shape!=b.shape: raise ValueError(name+' missing or mismatched masks')
        a=a>=128; b=b>=128
        tp=int((a&b).sum()); fn=int((a&~b).sum()); fp=int((~a&b).sum()); tn=int((~a&~b).sum())
        if not (tp+fn and fp+tn): raise ValueError(name+' needs cloth and non-cloth pixels')
        out.append([name,settings[name]['color'],settings[name]['lighting'],settings[name]['hue'],tp,fn,fp,tn,100*tp/(tp+fn),100*fp/(fp+tn)])
    with folder_for(ROOT/'results'/'test_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['Video','Color','Lighting','Hue','TP','FN','FP','TN','Cloak Removal Rate (%)','Wrong Replacement Rate (%)']); w.writerows([r[:8]+[round(x,2) for x in r[8:]] for r in out]); w.writerow(['AVERAGE']+['']*7+[round(float(np.mean([r[j] for r in out])),2) for j in (8,9)])
    print('Results saved: results/test_results.csv')
if __name__=='__main__':
    actions={'extract':extract,'ground_truth':ground_truth,'predict':predict,'evaluate':evaluate}
    if len(sys.argv)!=2 or sys.argv[1] not in actions: sys.exit('Use: py testing.py extract | ground_truth | predict | evaluate')
    actions[sys.argv[1]]()
