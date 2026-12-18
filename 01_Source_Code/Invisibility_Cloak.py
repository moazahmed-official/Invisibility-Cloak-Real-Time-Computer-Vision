# Invisibility Cloak - based on Labs 1, 2, 5, 7 and 8
# b: capture empty background, t: sample colour, c: clones, m: mask
# r: record/stop, q: quit
import cv2
import numpy as np
from collections import deque
from datetime import datetime
import time

# Lab 8: use the original helper if supplied with its model files.
try:
    from segment_tools import person_prob
except (ImportError, OSError, cv2.error):
    person_prob = None

SAME_AS_BACKGROUND = 35   # largest channel difference still counted as unchanged
MIN_CLOTH_AREA = 400      # pixels; smaller coloured spots are never the cloth
LOST_LIMIT = 15           # frames to wait near the last position before searching again
MIN_FEATURES = 30         # background points needed to judge camera movement
MOVE_PIXELS = 6           # image shift that counts as camera movement

def colour_mask(frame, hue):
    # Lab 2: HSV and inRange. New: circular hue range (including red).
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    low, high = hue - 15, hue + 15
    mask = cv2.inRange(hsv, (max(low, 0), 70, 45),
                       (min(high, 179), 255, 255))
    if low < 0:
        mask |= cv2.inRange(hsv, (180 + low, 70, 45), (179, 255, 255))
    elif high > 179:
        mask |= cv2.inRange(hsv, (0, 70, 45), (high - 180, 255, 255))
    return mask

def remove_background_colour(mask, frame, background, hue):
    # Cloth-coloured pixels that look the same as in the empty room are scenery, not cloth.
    unchanged = cv2.absdiff(frame, background).max(axis=2) <= SAME_AS_BACKGROUND
    mask[(colour_mask(background, hue) > 0) & unchanged] = 0
    return mask

def new_tracker(frame_shape):
    # Called on T: the cloth is inside the centre square at this moment.
    h, w = frame_shape[:2]
    position = np.zeros((h, w), np.uint8)
    position[h//2-12:h//2+12, w//2-12:w//2+12] = 255
    return {'position': position, 'area': None, 'lost': 0}

def forget_position(tracker):
    # Keep the cloth size, but stop expecting the cloth at its old place.
    if tracker is not None:
        tracker['position'] = None; tracker['lost'] = LOST_LIMIT

def select_cloth(contours, shape, tracker):
    """Return the one contour that is the tracked cloth, or None if that is uncertain."""
    contours = [c for c in contours if cv2.contourArea(c) >= MIN_CLOTH_AREA]
    chosen = None
    if tracker['position'] is not None:
        # Follow the cloth: a good part of it must be around where it was last seen.
        # Merely touching that area is not enough.
        step = shape[1] // 10
        near = cv2.dilate(tracker['position'], np.ones((step, step), np.uint8))
        overlaps = []
        for contour in contours:
            filled = np.zeros(shape, np.uint8)
            cv2.drawContours(filled, [contour], -1, 255, cv2.FILLED)
            overlap = np.count_nonzero(filled & near)
            smaller = min(np.count_nonzero(filled), np.count_nonzero(tracker['position']))
            overlaps.append(overlap if overlap >= 0.3*smaller else 0)
        if overlaps and max(overlaps) > 0:
            chosen = contours[int(np.argmax(overlaps))]
    elif contours:
        # Cloth was lost: accept a new region only if its size fits and it clearly stands out.
        area = tracker['area']
        fits = [c for c in contours if area is None or 0.3*area <= cv2.contourArea(c) <= 3*area]
        fits.sort(key=cv2.contourArea, reverse=True)
        if len(fits) == 1 or (len(fits) > 1 and cv2.contourArea(fits[0]) >= 2*cv2.contourArea(fits[1])):
            chosen = fits[0]
    if chosen is None:
        tracker['lost'] += 1
        if tracker['lost'] >= LOST_LIMIT: tracker['position'] = None
        return None
    size = cv2.contourArea(chosen)
    if tracker['area'] is None: tracker['area'] = size
    elif size >= 0.5*tracker['area']:        # do not learn from a mostly hidden cloth
        tracker['area'] = 0.9*tracker['area'] + 0.1*size
    tracker['position'] = np.zeros(shape, np.uint8)
    cv2.drawContours(tracker['position'], [chosen], -1, 255, cv2.FILLED)
    tracker['lost'] = 0
    return chosen

def clean_mask(mask, expand=False, tracker=None):
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
# Keep one object: the tracked cloth, or without a tracker the largest one.
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
                                 )

    if contours or tracker is not None:
        if tracker is None:
            chosen = max(contours, key=cv2.contourArea)
        else:
            chosen = select_cloth(contours, mask.shape, tracker)
        mask = np.zeros_like(mask)
        if chosen is not None:
            cv2.drawContours(mask, [chosen], -1, 255, cv2.FILLED)

    if expand:
        mask = cv2.dilate(mask, kernel, iterations=2)

    return mask

def cloak_alpha(frame, hue, history, background=None, tracker=None):
    # Part 3: clean and expand the current mask to cover coloured edges.
    mask = colour_mask(frame, hue)
    if background is not None:
        mask = remove_background_colour(mask, frame, background, hue)
    current = clean_mask(mask, expand=True, tracker=tracker).astype('float32') / 255
    history.append(current)
    # Give the current frame priority: no partial opacity on the cloak.
    mask = np.maximum(current, 0.15 * np.mean(history, axis=0) * (cv2.dilate(current, np.ones((5,5),np.uint8)) > 0))
    soft = cv2.GaussianBlur(mask, (7, 7), 0)
    return np.maximum(current, soft)

def blend(front, back, mask):
    # Lab 8: alpha blending.
    alpha = mask[:, :, None]
    return (alpha * front + (1 - alpha) * back).astype('uint8')

def foreground(frame, background):
    if person_prob is not None:
        prob = np.asarray(person_prob(frame), dtype=np.float32).squeeze()
        if prob.shape != frame.shape[:2]:
            prob = cv2.resize(prob, (frame.shape[1], frame.shape[0]))
        mask = (prob >= 0.30).astype(np.uint8) * 255
    else:
        # Lab 1: background difference fallback.

        difference = cv2.absdiff(frame, background)
        gray = cv2.cvtColor(difference, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid = np.zeros_like(mask)
    for contour in contours:
        # Only fill contours that are large enough to be a person.
        if cv2.contourArea(contour) >= 300:
            cv2.drawContours(solid, [contour], -1, 255, cv2.FILLED)
    return cv2.GaussianBlur(solid, (5, 5), 0).astype('float32') / 255

def fade(age):
    return max(0.0, min(1.0, (10 - age) / 7))

def person_position(mask):
    moments = cv2.moments((mask >= 0.5).astype(np.uint8))
    if moments['m00'] < 300:
        return None
    return (moments['m10']/moments['m00'], moments['m01']/moments['m00'])

def moved_enough(position, previous, width):
    return previous is None or np.hypot(position[0]-previous[0], position[1]-previous[1]) >= 0.12 * width

def brightness_shifts(frame, background, cloak_mask, person):
    # Median brightness change in each of the eight border patches that is mostly empty.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    reference = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    ph, pw = max(1,h//6), max(1,w//6)
    shifts = []
    for y in (0,(h-ph)//2,h-ph):
        for x in (0,(w-pw)//2,w-pw):
            if y == (h-ph)//2 and x == (w-pw)//2: continue
            region = np.s_[y:y+ph,x:x+pw]
            valid = (cloak_mask[region]<.1) & (person[region]<.1)
            if np.count_nonzero(valid)>=valid.size*.6:
                shifts.append(float(np.median((gray[region]-reference[region])[valid])))
    return shifts

def lighting_changed(frame, background, cloak_mask, person):
    shifts = brightness_shifts(frame, background, cloak_mask, person)
    return len(shifts)>=5 and (sum(v>=18 for v in shifts)>=5 or sum(v<=-18 for v in shifts)>=5)

def adjust_brightness(background, shift):
    # Brighten or darken the stored room; the live frame is never altered.
    return np.clip(background.astype(np.int16) + int(round(shift)), 0, 255).astype(np.uint8)

# ---------- camera movement ----------
def find_features(image, mask=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.ORB_create(nfeatures=600, fastThreshold=10).detectAndCompute(gray, mask)

def camera_moved(reference, frame, foreground_mask):
    """True if the background points are no longer where they were captured.

    reference is find_features(background). Returns False when unsure."""
    points, descriptors = reference
    if descriptors is None or len(points) < MIN_FEATURES:
        return False                                   # plain room: cannot be judged
    visible = (foreground_mask < 0.5).astype(np.uint8) * 255
    expected = sum(1 for k in points if visible[int(k.pt[1]), int(k.pt[0])])
    if expected < MIN_FEATURES:
        return False                                   # people cover most of the room
    now_points, now_descriptors = find_features(frame, visible)
    matches = []
    if now_descriptors is not None:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = [m for m in matcher.match(descriptors, now_descriptors) if m.distance <= 50]
    enough = max(8, 0.1*expected)
    if len(matches) < enough:
        return True                                    # the captured view has gone
    old = np.float32([points[m.queryIdx].pt for m in matches])
    new = np.float32([now_points[m.trainIdx].pt for m in matches])
    in_place = np.count_nonzero(np.linalg.norm(new-old, axis=1) <= MOVE_PIXELS)
    matrix, inliers = cv2.estimateAffinePartial2D(old, new, ransacReprojThreshold=3)
    if matrix is None or np.count_nonzero(inliers) < 12:
        return bool(in_place < enough)                 # no common motion and nothing in place
    if in_place >= np.count_nonzero(inliers):
        return False                                   # most points stayed: only an object moved
    h, w = frame.shape[:2]
    corners = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    moved = corners @ matrix[:, :2].T + matrix[:, 2] - corners
    return bool(np.linalg.norm(moved, axis=1).max() > MOVE_PIXELS)

def live_protection(frame, background, person, lighting_warning):
    solid = (person >= 0.5).astype(np.uint8)
    if not lighting_warning:
        nearby = cv2.dilate(solid, np.ones((25,25), np.uint8))
        difference = cv2.absdiff(frame, background).max(axis=2)
        solid = np.maximum(solid, ((difference > 35) & (nearby > 0)).astype(np.uint8))
    return np.maximum(person, solid.astype(np.float32))

# Part 6: sample a patch, including circular hue for red.
def sample_hue(frame):
    h,w=frame.shape[:2]
    patch=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)[h//2-12:h//2+12,w//2-12:w//2+12]
    valid=patch[(patch[:,:,1]>=70)&(patch[:,:,2]>=45)]
    if len(valid)<patch.shape[0]*patch.shape[1]*.6:
        return None
    angles=valid[:,0]*np.pi/90
    z=np.mean(np.exp(1j*angles))
    if abs(z)<.85: return None
    return int(round(np.angle(z)*90/np.pi))%180

# Part 4: temporal clones, oldest first, live person last.
def render_clones(frame, person, clones, now, background, lighting_warning):
    output = frame.copy()
    for old, mask, created in clones:
        output = blend(old, output, mask * fade(now-created))
    return blend(frame, output, live_protection(frame, background, person, lighting_warning))

# Part 5: camera, modes and controls.
def main():
    if input("Do all participants agree to use the camera? (y/n): ").strip().lower() != "y": return
    cap=cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Could not open camera.'); cap.release(); return
    print('Only record consenting participants.')
    if person_prob is None: print('Model unavailable: background difference fallback.')
    background=None; hue=None; mode=1; show_mask=False
    history=deque(maxlen=2); clones=deque(maxlen=6)
    samples=[]; capture_start=None; last_clone=time.monotonic()
    last_position=None; writer=None; raw_writer=None; light_since=None; light_warning=False; last_light_check=-1; light_detected=False
    tracker=None; features=None; adjusted=None; light_shift=0; moved_since=None; move_warning=False
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            frame=cv2.flip(frame,1); h,w=frame.shape[:2]; now=time.monotonic()
            if background is not None and background.shape!=frame.shape:
                background=None; adjusted=None; clones.clear(); history.clear(); forget_position(tracker)
                move_warning=False; light_warning=False; light_detected=False
            # Part 1: time to step away, then collect empty-room frames.
            if capture_start is not None:
                elapsed=now-capture_start
                if 3<=elapsed<5 and len(samples)<40: samples.append(frame.copy())
                if elapsed>=5:
                    if samples:
                        # A successful capture is what clears the warnings.
                        background=np.median(samples,axis=0).astype(np.uint8); features=find_features(background)
                        adjusted=background; light_shift=0; light_since=None; light_warning=False; light_detected=False; last_light_check=-1
                        moved_since=None; move_warning=False
                        if len(features[0])<MIN_FEATURES: print('Plain background: camera movement cannot be detected.')
                    samples.clear(); capture_start=None; history.clear(); clones.clear(); last_position=None; last_clone=now; forget_position(tracker)
            output=frame.copy(); mask=np.zeros((h,w),np.float32)
            status='Normal'
            if capture_start is not None:
                status='Leave view: '+str(max(0,int(np.ceil(5-(now-capture_start)))))
            elif background is not None and (light_warning or move_warning) and mode!=1:
                pass                                   # background unreliable: show the live view
            elif mode==2:
                status='Cloak: B background, T colour'
                if background is not None and hue is not None:
                    mask=cloak_alpha(frame,hue,history,adjusted,tracker); output=blend(adjusted,frame,mask)
                    status=f'Cloak | Hue {hue}'
                    if tracker['lost']: status='Cloth not found: show it or press T'
            elif mode==3:
                status='Clone mode: model required'
                if background is None:
                    status='Press B and leave camera view first'
                else:
                    try:
                        mask=foreground(frame,adjusted)
                        position=person_position(mask)
                        while clones and fade(now-clones[0][2])==0: clones.popleft()
                        if not clones: last_position=None
                        if position is not None and now-last_clone>=2 and moved_enough(position,last_position,w):
                            clones.append((frame.copy(),mask.copy(),now)); last_clone=now; last_position=position
                        output=render_clones(frame,mask,clones,now,adjusted,light_warning)
                        status=f'Clones: {len(clones)} | Move to leave a copy'
                    except (cv2.error,ValueError) as e:
                        status='Segmentation failed'; print(e)
            if background is not None and capture_start is None and not (light_warning or move_warning):
                if now-last_light_check>=.25:
                    person = mask if mode==3 else foreground(frame,adjusted)
                    excluded=cv2.dilate(person,np.ones((21,21),np.uint8))
                    cloth=mask if mode==2 else np.zeros_like(mask)
                    light_detected=lighting_changed(frame,background,cloth,excluded)
                    shifts=brightness_shifts(frame,background,cloth,excluded)
                    light_shift=float(np.median(shifts)) if len(shifts)>=3 else 0
                    adjusted=adjust_brightness(background,light_shift) if abs(light_shift)>=3 else background
                    if not light_detected:
                        # The fallback mask marks every change, so it cannot be used to hide people here.
                        hidden=np.maximum(excluded,cloth) if person_prob is not None else cloth
                        if camera_moved(features,frame,hidden):
                            if moved_since is None: moved_since=now
                        else: moved_since=None
                    last_light_check=now
                if light_detected:
                    if light_since is None: light_since=now
                    if now-light_since>=1: light_warning=True
                else: light_since=None
                move_warning=moved_since is not None and now-moved_since>=1
                if light_warning or move_warning:      # drop everything built on the old background
                    history.clear(); clones.clear(); last_position=None; forget_position(tracker)
            if capture_start is None:                  # keep the countdown visible
                if move_warning: status='Camera moved: step out and press B'
                elif light_warning: status='Lighting changed: step out and press B'
            # Part 7: record effect or raw test footage, without HUD.
            if writer is not None: writer.write(output)
            if raw_writer is not None: raw_writer.write(frame)
            if show_mask: output=cv2.cvtColor((mask*255).astype(np.uint8),cv2.COLOR_GRAY2BGR)
            cv2.rectangle(output,(0,0),(w,66),(30,30,30),-1)
            cv2.putText(output,status+(' | REC' if writer is not None or raw_writer is not None else ''),(8,22),0,.55,(255,255,255),1)
            cv2.putText(output,'1 normal  2 cloak  3 fading clones  B background  T colour',(8,42),0,.42,(255,255,255),1)
            cv2.putText(output,'M mask  C clear  R record  V raw test  S save test  Q quit',(8,60),0,.42,(255,255,255),1)
            cv2.rectangle(output,(w//2-12,h//2-12),(w//2+12,h//2+12),(255,150,0),1)
            cv2.imshow('Invisibility Cloak',output)
            key=cv2.waitKey(1)&255
            if key==ord('q'): break
            if key in map(ord,'123'):
                if mode==2: forget_position(tracker)   # the cloth may move while another mode runs
                mode=int(chr(key)); clones.clear(); history.clear(); last_position=None; last_clone=now
            elif key==ord('b'):
                capture_start=now; samples.clear(); clones.clear(); history.clear()
            elif key==ord('t'):
                chosen=sample_hue(frame)
                if chosen is not None:
                    hue=chosen; history.clear(); tracker=new_tracker(frame.shape); print('Hue:',hue)
                    reference=None if light_warning or move_warning else adjusted
                    cloak_alpha(frame,hue,deque(maxlen=2),reference,tracker)   # note the cloth's place and size
                    if tracker['area'] is None: print('No cloth separate from the background in the centre square.')
                else: print('Fill centre square with one saturated cloth colour.')
            elif key==ord('m'): show_mask=not show_mask
            elif key==ord('c'): clones.clear(); last_clone=now; last_position=None
            elif key==ord('s'):
                stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                cv2.imwrite(stamp+'_frame.png',frame); cv2.imwrite(stamp+'_mask.png',(mask*255).astype(np.uint8))
            elif key in (ord('r'),ord('v')):
                current=writer if key==ord('r') else raw_writer
                if current is not None: current.release(); current=None
                else:
                    if input("Do all participants agree to save this video? (y/n): ").strip().lower() != "y": continue
                    fps=cap.get(cv2.CAP_PROP_FPS); fps=fps if 1<=fps<=120 else 20
                    filename=datetime.now().strftime(('Effect_' if key==ord('r') else 'Video_')+'%Y%m%d_%H%M%S.mp4')
                    current=cv2.VideoWriter(filename,cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
                    if not current.isOpened(): current.release(); current=None; print('Recording failed')
                    else: print(filename)
                if key==ord('r'): writer=current
                else: raw_writer=current
    finally:
        for item in (writer,raw_writer):
            if item is not None: item.release()
        cap.release(); cv2.destroyAllWindows()
if __name__=='__main__': main()
