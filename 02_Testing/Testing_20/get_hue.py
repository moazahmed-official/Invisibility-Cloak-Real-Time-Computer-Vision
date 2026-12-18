import cv2, csv, sys
from testing import ROOT, IDS, META, rows, video
from Invisibility_Cloak import sample_hue

def main():
    settings = rows()
    for name in IDS:
        if settings[name]['hue'].strip():
            print(name, 'already set'); continue
        cap = video(name)
        ok, frame = cap.read(); cap.release()
        if not ok: raise RuntimeError(name + ' cannot read first frame')
        while True:
            print(name, ': select a small cloth-only area in the first frame; ENTER confirms, C cancels')
            x,y,w,h = map(int, cv2.selectROI(name, frame, False, False))
            cv2.destroyAllWindows()
            if w < 24 or h < 24:
                print('Select at least 24 x 24 pixels, or Ctrl+C to stop'); continue
            hue = sample_hue(frame[y:y+h,x:x+w])
            if hue is None:
                print('Invalid colour sample; try again'); continue
            settings[name]['hue'] = str(hue)
            with META.open('w', newline='', encoding='utf-8-sig') as f:
                writer = csv.DictWriter(f, fieldnames=['video','color','lighting','hue'])
                writer.writeheader(); writer.writerows(settings.values())
            print(name, 'Hue:', hue); break
if __name__ == '__main__': main()
