"""Cube box selection and OpenCV edge estimators for the deployed detector."""
import math

import cv2
import numpy as np


def angle_of_box(points):
    # 이미지 y축은 아래 방향이므로 부호를 반전한다.
    dx, dy = points[1] - points[0]
    return math.degrees(math.atan2(-float(dy), float(dx))) % 90.0


def color_mask(roi):
    # 빨간 점과 주황색 큐브를 구분하기 위해 중심부의 색상각을 기준으로 삼는다.
    # 저채도의 흰 배경은 제외한다. 실제 두 색이 같으면 분리되지 않을 수 있다.
    h,w=roi.shape[:2]
    hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
    hue,sat,val=cv2.split(hsv)
    u,v=max(1,w//9),max(1,h//9)
    patch=hsv[h//2-v:h//2+v+1,w//2-u:w//2+u+1]
    usable=patch[(patch[:,:,1]>42)&(patch[:,:,2]>42)]
    if len(usable)<max(3,patch.shape[0]*patch.shape[1]//5):
        return np.zeros_like(sat)
    angles=usable[:,0].astype(float)*np.pi/90
    mid=math.atan2(np.sin(angles).mean(),np.cos(angles).mean())*90/np.pi
    diff=np.abs((hue.astype(float)-mid+90)%180-90)
    mask=((diff<=7)&(sat>=max(38,np.median(usable[:,1])*0.30))&(val>38)).astype(np.uint8)*255
    if min(w,h)>=18:
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)))
    return mask


def estimate(roi, color, ref):
    """배경과 다른 밝기나 색을 가진 중앙의 정사각형 후보를 찾는다."""
    h, w = roi.shape[:2]
    if min(h, w) < 12:
        return None
    blur = cv2.GaussianBlur(roi, (3, 3), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    dist = np.linalg.norm(lab - np.median(border, axis=0), axis=2)
    # 붉은색·주황색 큐브와 어두운 작업판을 구분할 색상 차이.
    b, g, r = cv2.split(blur.astype(np.int16))
    red = np.clip(r - np.maximum(g, b), 0, 255).astype(np.uint8)
    channels = [color, red, np.clip(dist, 0, 255).astype(np.uint8),
                cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)[:, :, 1]]
    best = None
    for channel in channels:
        if np.ptp(channel) < 12:
            continue
        _, mask = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        for binary in ([mask] if channel is color else [mask,cv2.bitwise_not(mask)]):
            contours = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
            for c in contours:
                x, y, cw, ch = cv2.boundingRect(c)
                if x <= 0 or y <= 0 or x + cw >= w or y + ch >= h:
                    continue
                area = cv2.contourArea(c)
                if area < max(45, 0.025 * w * h):
                    continue
                rect = cv2.minAreaRect(c)
                (cx, cy), (a, b), _ = rect
                if min(a, b) < 7 or min(a, b) / max(a, b) < 0.66:
                    continue
                rx,ry,rw,rh=ref
                center_dist=math.hypot((cx+0.5-rx)/rw,(cy+0.5-ry)/rh)
                if cw>1.22*rw+1 or ch>1.22*rh+1 or cw<0.47*rw or ch<0.47*rh:
                    continue
                fill = area / (a * b)
                if center_dist > 0.25 or fill < 0.76:
                    continue
                length = cv2.arcLength(c, True)
                for ratio in (0.025, 0.035, 0.045, 0.055):
                    poly = cv2.approxPolyDP(c, ratio * length, True)
                    if len(poly) == 4 and cv2.isContourConvex(poly):
                        break
                else:
                    continue
                corners = cv2.boxPoints(rect)
                score = fill + min(a, b)/max(a, b) - 1.5*center_dist + area/(w*h)
                if channel is color:
                    score+=0.22
                if channel is red and red[int(cy), int(cx)] > 28:
                    score += 0.15
                if best is None or score > best[0]:
                    best = (score, angle_of_box(corners), corners, c, channel is color)
    return None if best is None else best[1:]


def crop(img, box, factor):
    cx, cy, w, h = box
    H, W = img.shape[:2]
    x = max(0, math.floor(cx-factor*w/2))
    y = max(0, math.floor(cy-factor*h/2))
    right = min(W, math.ceil(cx+factor*w/2))
    bottom = min(H, math.ceil(cy+factor*h/2))
    return img[y:bottom, x:right], x, y


def tile(roi, text, poly=None, label=False):
    h, w = roi.shape[:2]
    s = 216.0/max(h, w)
    dw, dh = max(1,round(w*s)), max(1,round(h*s))
    pic = cv2.resize(roi,(dw,dh),interpolation=cv2.INTER_NEAREST)
    frame = np.full((270,240,3), 30, np.uint8)
    x, y = (240-dw)//2, 41+(216-dh)//2
    frame[y:y+dh,x:x+dw] = pic
    color = (250,201,78) if label else ((80,230,105) if poly is not None else (90,146,255))
    if poly is not None:
        pts = np.rint((poly+0.5)*[dw/w,dh/h]-0.5+[x,y]).astype(np.int32)
        cv2.polylines(frame,[pts],True,color,2,cv2.LINE_AA)
    cv2.putText(frame,text,(10,26),cv2.FONT_HERSHEY_SIMPLEX,0.54,color,1,cv2.LINE_AA)
    return frame


def red_retry(roi,ref):
    """기존 2배 검출 실패 시에만 호출. 주황색 큐브와 접한 빨간 영역을 확인한다."""
    h,w=roi.shape[:2]
    rx,ry,rw,rh=ref
    if min(h,w)<12:
        return None,'too_small',roi
    H,S,V=cv2.split(cv2.cvtColor(roi,cv2.COLOR_BGR2HSV))
    hue=(H.astype(np.int16)+90)%180-90
    red=((hue>=-12)&(hue<=2)&(S>=92)&(V>=65)).astype(np.uint8)
    # 작은 색 잡음은 무시하고 주황색과 닿는 빨간 영역만 검사한다.
    n,ids,stats,_=cv2.connectedComponentsWithStats(red,8)
    sizes=stats[:,cv2.CC_STAT_AREA].copy()
    sizes[0]=0
    red=(sizes[ids]>=max(8,0.045*rw*rh)).astype(np.uint8)
    orange=((hue>=5)&(hue<=23)&(S>=85)&(V>=52)).astype(np.uint8)
    diag=np.zeros_like(roi)
    diag[red>0]=(40,40,235)
    diag[orange>0]=(255,255,255)
    if not red.any():
        return None,'no_red',diag
    k=np.ones((3,3),np.uint8)
    close_red=cv2.dilate(red,k,iterations=2)
    found=False
    for c in cv2.findContours(orange,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]:
        area=cv2.contourArea(c)
        if area<max(38,0.30*rw*rh):
            continue
        body=np.zeros_like(red)
        cv2.drawContours(body,[c],-1,1,-1)
        if np.count_nonzero(body & close_red)<3:
            continue
        found=True
        x,y,cw,ch=cv2.boundingRect(c)
        if x==0 or y==0 or x+cw>=w or y+ch>=h:
            continue
        if not (0.64*rw<=cw<=1.22*rw+1 and 0.64*rh<=ch<=1.22*rh+1):
            continue
        rect=cv2.minAreaRect(c)
        (mx,my),(a,b),_=rect
        if min(a,b)<7 or min(a,b)/max(a,b)<0.56 or area/(a*b)<0.78:
            continue
        if math.hypot((mx+.5-rx)/rw,(my+.5-ry)/rh)>0.18:
            continue
        if cv2.pointPolygonTest(c,(float(rx-.5),float(ry-.5)),False)<0:
            continue
        hull=cv2.convexHull(c)
        if area/cv2.contourArea(hull)<0.9:
            continue
        if not any(len(cv2.approxPolyDP(hull,e*cv2.arcLength(hull,True),True))==4
                   for e in (0.03,0.04,0.05,0.06)):
            continue
        poly=cv2.boxPoints(rect)
        return (angle_of_box(poly),poly,c,True),'red_candidate',diag
    return None,'shape_rejected' if found else 'no_red_contact',diag


def check_roi(roi,ref):
    base=estimate(roi,color_mask(roi),ref)
    if base is not None:
        return base,'original',None
    return red_retry(roi,ref)


def separate_marker(roi,ref):
    """Find a red marker touching a central orange component. Reject uncertain fits."""
    h,w=roi.shape[:2]
    rx,ry,rw,rh=ref
    if min(h,w)<12:
        return None,'small'
    hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
    H,S,V=cv2.split(hsv)
    hue=(H.astype(np.int16)+90)%180-90
    red=((hue>=-15)&(hue<=1)&(S>=90)&(V>=60)).astype(np.uint8)
    _,ids,stats,_=cv2.connectedComponentsWithStats(red,connectivity=8)
    sizes=stats[:,cv2.CC_STAT_AREA].copy()
    sizes[0]=0
    red=(sizes[ids]>=max(8,.043*rw*rh)).astype(np.uint8)
    if not red.any():
        return None,'no_red'
    # On a tiny cube a fixed threshold cuts away the antialiased perimeter.
    # Use the hue in the box centre to separate orange from the red marker.
    yy,xx=np.ogrid[:h,:w]
    core=(np.abs(xx+.5-rx)<=rw*.16)&(np.abs(yy+.5-ry)<=rh*.16)
    good=core&(S>=75)&(V>=55)
    if good.sum()<max(6,.55*core.sum()):
        return None,'weak_core'
    mid=float(np.median(hue[good]))
    if not 4<=mid<=22:
        return None,'weak_core'
    lo=max(2,min(4,round(mid*.36)-1))
    candidates=[]
    touched=False
    for low in (lo,lo+1,lo+2):
        fit,reason=fit_orange(ref,hue,S,V,red,core,good,mid,low)
        if reason not in ('no_contact','no_orange'):
            touched=True
        if fit is not None:
            candidates.append(fit)
    if not touched:
        return None,'no_contact'
    # Use the most representative supported angle, respecting square symmetry.
    if len(candidates)>=2:
        angles=np.array([q[0] for q in candidates])
        dist=np.abs((angles[:,None]-angles[None,:]+45)%90-45)
        i=int(np.argmin(dist.sum(axis=1)))
        if np.count_nonzero(dist[i]<=6)>=2:
            return candidates[i],'red_fit'
    return None,'uncertain_red'

def fit_orange(ref,hue,S,V,red,core,good,mid,low):
    rx,ry,rw,rh=ref
    h,w=hue.shape
    orange=((hue>=low)&(hue<=min(27,mid+10))&(S>=max(65,.46*np.median(S[good])))&(V>=max(48,.46*np.median(V[good])))).astype(np.uint8)
    k=cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
    orange=cv2.morphologyEx(orange,cv2.MORPH_CLOSE,k)
    n,labels,stats,_=cv2.connectedComponentsWithStats(orange,connectivity=8)
    if n<2:
        return None,'no_orange'
    votes=np.bincount(labels[core],minlength=n)
    j=int(np.argmax(votes[1:]))+1
    if votes[j]<.6*core.sum():
        return None,'no_orange'
    body=(labels==j).astype(np.uint8)
    if (body & cv2.dilate(red,np.ones((3,3),np.uint8),iterations=2)).sum()<3:
        return None,'no_contact'
    # Fit from the core-connected component only. Discard isolated contour spikes.
    x,y,cw,ch,area=stats[j]
    if x<=0 or y<=0 or x+cw>=w or y+ch>=h or not (.60*rw<=cw<=1.23*rw and .60*rh<=ch<=1.23*rh):
        return None,'extent'
    if not .34*rw*rh<=area<=1.15*rw*rh:
        return None,'area'
    c=max(cv2.findContours(body,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[-2],key=cv2.contourArea)
    if cv2.contourArea(c)<.84*max(1,cv2.contourArea(cv2.convexHull(c))):
        return None,'irregular'
    angles=np.deg2rad(np.arange(-45,45,1,dtype=np.float32))
    axes=np.stack([np.cos(angles),-np.sin(angles)],axis=0)
    ortho=np.stack([-axes[1],axes[0]],axis=0)
    pts=c[:,0,:].astype(np.float32)
    a,b=pts@axes,pts@ortho
    def limits(proj):
        z=np.sort(proj,axis=0)
        n=max(2,int(round(.16*len(pts))))
        return z[1:n].mean(axis=0), z[-n:-1].mean(axis=0)
    a0,a1=limits(a)
    b0,b1=limits(b)
    # Minimize the trimmed mean distance to the nearest side of a rectangle.
    residual=np.minimum(np.minimum(np.abs(a-a0),np.abs(a-a1)),np.minimum(np.abs(b-b0),np.abs(b-b1)))
    i=int(np.argmin(np.minimum(residual,2.).mean(axis=0)))
    u,v=axes[:,i],ortho[:,i]
    da,db=float(a1[i]-a0[i]),float(b1[i]-b0[i])
    if min(da,db)<7 or min(da,db)<.53*max(da,db):
        return None,'aspect'
    center=.5*((a0[i]+a1[i])*u+(b0[i]+b1[i])*v)
    if math.hypot((center[0]+.5-rx)/rw,(center[1]+.5-ry)/rh)>.16:
        return None,'offset'
    poly=np.array([center+su*(da/2)*u+sv*(db/2)*v for su,sv in [(-1,-1),(1,-1),(1,1),(-1,1)]],np.float32)
    inside=cv2.fillConvexPoly(np.zeros_like(body),np.rint(poly).astype(np.int32),1)
    overlap=(inside & body).sum()/max(1,(inside | body).sum())
    if overlap<.78 or (inside & red).sum()>.07*inside.sum():
        return None,'poor_fit'
    return (angle_of_box(poly),poly,c,True),'red_fit'



def compare_roi(roi,ref):
    old,method,_=check_roi(roi,ref)
    fit,reason=separate_marker(roi,ref)
    old_deg='' if old is None else round((float(old[0])+45)%90-45,2)
    if fit is not None:
        return fit,reason,old_deg,method
    if reason=='uncertain_red' and old is None:
        return None,reason,old_deg,method
    return old,method,old_deg,method

def cube_box(result):
    boxes = result.boxes
    if boxes is None or not len(boxes):
        return None, 'NO CUBE'
    ids = np.flatnonzero(boxes.cls.cpu().numpy() == 0)
    if not len(ids):
        return None, 'NO CUBE'
    if len(ids) > 1:
        return None, 'MULTIPLE CUBES'
    i = int(ids[0])
    box = boxes.xywh[i].cpu().numpy().astype(float)
    if not np.isfinite(box).all() or min(box[2:]) < 2:
        return None, 'INVALID BOX'
    return (*box, float(boxes.conf[i])), ''
