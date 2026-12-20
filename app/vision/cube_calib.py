#!/usr/bin/env python3
"""Camera calibration for the packaged Jetson detector.
grid -> live -> register -> live --robot. Optional lens before grid.
"""
import argparse
import csv
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import cv2
import numpy as np

ROOT = Path.cwd()
ORDER = 'ABCDEFGHI'
CORNERS = [0,2,8,6]
CHECKS = [1,3,4,5,7]
WINDOW = 'Cube calibration'
N = 15

def newdir(kind):
    p=ROOT/datetime.now().strftime('calib_'+kind+'_%Y%m%d_%H%M%S_%f')
    p.mkdir()
    return p

def write(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')

def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))

def latest(kind):
    paths=sorted(ROOT.glob('calib_'+kind+'_*/'+kind+'.json'))
    if not paths:
        sys.exit('먼저 '+kind+' 단계를 완료하세요.')
    return paths[-1]

def archive(p):
    print('결과 ZIP',shutil.make_archive(str(p),'zip',p.parent,p.name),flush=True)

def number(prompt):
    while True:
        try:
            x=float(input(prompt))
            if np.isfinite(x) and x>0:return x
        except ValueError:pass
        print('양수를 mm 단위로 입력하세요.')

def warp(H,points):
    p=np.asarray(points,float).reshape(-1,2)
    z=np.column_stack([p,np.ones(len(p))])@np.asarray(H,float).T
    if np.min(abs(z[:,2]))<1e-9:raise ValueError('좌표 변환 실패')
    return z[:,:2]/z[:,2:]

def undist(uv,lens):
    uv=np.asarray(uv,float).reshape(-1,2)
    if not lens:return uv
    K=np.array(lens['K'],float)
    return cv2.undistortPoints(uv.reshape(-1,1,2),K,np.array(lens['D'],float),P=K).reshape(-1,2)

def world(cal,uv):
    return warp(cal['H'],undist(uv,cal['lens']))

def square_median(angles):
    if not len(angles):return None
    a=np.array(angles,float)
    mid=np.angle(np.mean(np.exp(1j*a*np.pi/45)))*45/np.pi
    return float((mid+np.median((a-mid+45)%90-45)+45)%90-45)

def fit_grid(raw,w,h,size,lens=None):
    if lens and list(size)!=lens['size']:raise ValueError('렌즈 보정과 영상 크기가 달라요.')
    raw=np.array(raw,float)
    src=undist(raw,lens)
    dst=np.array([[(j%3)*w/2,(2-j//3)*h/2] for j in range(9)],float)
    p=src[CORNERS].astype(np.float32)
    if not cv2.isContourConvex(p) or cv2.contourArea(p,oriented=True)<=0:
        raise ValueError('A C I G의 순서와 위치를 확인하세요.')
    H=cv2.getPerspectiveTransform(p,dst[CORNERS].astype(np.float32))
    if not np.isfinite(H).all() or np.linalg.matrix_rank(H)<3:raise ValueError('기준점이 겹쳐요.')
    mapped=warp(H,src)
    errors=np.linalg.norm(mapped-dst,axis=1)
    return dict(frame='board',size=list(size),width_mm=w,height_mm=h,uv=raw.tolist(),H=H.tolist(),
                lens=lens,targets=dst.tolist(),measured=mapped.tolist(),
                check_mm={ORDER[i]:float(errors[i]) for i in CHECKS},
                feature='YOLO V2 cube box center, fixed cube on board',
                yaw='CCW from +X toward +Y, degrees mod90, unverified')

def register(cal,refs):
    # Proper rigid board -> robot transformation from three non-collinear references.
    board=np.array(cal['targets'])[[6,8,0]]
    target=np.array(refs,float)
    a=target[1]-target[0];b=target[2]-target[0]
    if not np.isfinite(target).all() or a[0]*b[1]-a[1]*b[0]<=0:
        raise ValueError('G, I, A 순서와 로봇 오른손 좌표축(+Z 위)을 확인하세요.')
    U,_,Vt=np.linalg.svd((board-board.mean(0)).T@(target-target.mean(0)))
    R=Vt.T@U.T
    T=np.eye(3);T[:2,:2]=R;T[:2,2]=target.mean(0)-R@board.mean(0)
    residual=np.linalg.norm(warp(T,board)-target,axis=1)
    data=dict(cal,frame='robot',board_to_robot=T.tolist(),H=(T@np.array(cal['H'])).tolist(),
              refs_GIA_mm=target.tolist(),reference_residual_mm=residual.tolist())
    data['targets']=warp(T,cal['targets']).tolist()
    data['measured']=warp(T,cal['measured']).tolist()
    return data

def angle_mm(cal,roi,ref,x,y,red):
    fit,_,_,_=red.compare_roi(roi,ref)
    if fit is None:return None
    # Fit in the calibrated plane using the detected contour, not the screen angle.
    contour=fit[2].reshape(-1,2).astype(float)+[x,y]
    if len(contour)<4:return None
    xy=world(cal,contour).astype(np.float32)
    rect=cv2.minAreaRect(xy)
    a,b=rect[1]
    if min(a,b)<=0 or min(a,b)<.62*max(a,b):return None
    edge=np.diff(cv2.boxPoints(rect)[:2],axis=0)[0]
    return float((np.degrees(np.arctan2(edge[1],edge[0]))+45)%90-45)

def text(im,msg,x,y,color=(235,235,235),scale=.60):
    cv2.putText(im,msg,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)

class Monitor:
    def __init__(self,args,red):
        self.args,self.red=args,red
        self.mode=args.mode
        self.size=None
        self.done=False
        self.out=newdir(self.mode)
        self.history=deque(maxlen=N)
        self.points=[]
        self.frames=[]
        self.event=None
        self.n=0
        self.note='Wait for READY'
        self.lens=None
        if self.mode=='grid':
            self.w=number('A에서 C까지 가로 거리(mm) > ')
            self.h=number('A에서 G까지 세로 거리(mm) > ')
            self.lens=read(latest('lens')) if args.lens else None
            print('렌즈 보정',bool(self.lens),'| A B C / D E F / G H I 순서')
        elif self.mode=='live':
            path=args.file or latest('robot' if args.robot else 'grid')
            self.cal=read(path)
            print('사용 보정 파일',path,flush=True)
            self.hull=cv2.convexHull(np.array(self.cal['uv'],np.float32)[CORNERS])
        elif self.mode=='lens':
            self.pattern=tuple(args.pattern)
            self.square=number('인쇄한 보정판의 한 칸 변 길이(mm) > ')
            self.corners=[]
        print('저장 위치',self.out,flush=True)
    def mouse(self,event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN:self.event='save'
        if event==cv2.EVENT_RBUTTONDOWN:self.event='undo'
    def init(self,im):
        self.size=[im.shape[1],im.shape[0]]
        obj=self.cal if self.mode=='live' else self.lens
        if obj and obj['size']!=self.size:raise ValueError('보정 당시와 해상도가 달라요. 카메라 설정을 확인하세요.')
        cv2.namedWindow(WINDOW,cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW,self.mouse)
    def add(self,r,filename=''):
        self.n+=1
        im=r.orig_img
        if self.size is None:self.init(im)
        if [im.shape[1],im.shape[0]]!=self.size:raise ValueError('영상 해상도가 바뀌었습니다.')
        if str(r.names[0]).lower()!='cube':raise ValueError('클래스 0이 cube가 아닙니다.')
        event=self.event;self.event=None
        pic=im.copy()
        if self.mode=='lens':
            return self.lens_view(pic,event)
        if self.mode=='grid' and event=='undo' and self.points:
            self.points.pop();self.frames.pop();self.history.clear()
            self.note='Undone'
        if self.mode=='grid' and len(self.points)==9:
            return self.draw(pic,'9 / 9   Q = finish  |  right click = undo','All points recorded')
        box,why=self.red.cube_box(r)
        if box is None:
            self.history.clear()
        else:
            u,v,w,h,conf=box
            yaw=None
            if self.mode=='live':
                if cv2.pointPolygonTest(self.hull,(float(u),float(v)),False)<0:
                    why='Outside grid'
                else:
                    roi,x,y=self.red.crop(im,box[:4],2.)
                    yaw=angle_mm(self.cal,roi,(u-x,v-y,w,h),x,y,self.red)
            if why:
                self.history.clear()
            else:
                self.history.append((u,v,yaw))
            cv2.rectangle(pic,(round(u-w/2),round(v-h/2)),(round(u+w/2),round(v+h/2)),(235,205,35),1)
            cv2.drawMarker(pic,(round(u),round(v)),(10,255,65),cv2.MARKER_CROSS,9,1)
        ready=False
        if len(self.history)==N:
            uv=np.array([pt[:2] for pt in self.history])
            mid=np.median(uv,axis=0)
            ready=np.max(np.linalg.norm(uv-mid,axis=1))<=2.5
        status='READY' if ready else why or 'Hold still  %d/%d'%(len(self.history),N)
        if self.mode=='grid':
            if event=='save' and ready:
                if any(np.linalg.norm(mid-p)<5 for p in self.points):
                    self.note='Already sampled here. Move the cube.'
                else:
                    self.note='Saved '+ORDER[len(self.points)]
                    self.points.append(mid);self.frames.append(im.copy());self.history.clear()
                    print(self.note,np.round(mid,2),flush=True)
                    status='Move to next point' if len(self.points)<9 else 'Press Q to finish'
            elif event=='save':self.note='Not saved. Wait for READY.'
            for i,p in enumerate(self.points):
                text(pic,ORDER[i],round(p[0]),round(p[1]),(0,255,255))
            key=ORDER[len(self.points)] if len(self.points)<9 else 'DONE'
            return self.draw(pic,'Next: '+key+'    '+status,self.note+'  |  Left: save   Right: undo   Q: finish')
        cv2.polylines(pic,[np.rint(self.hull).astype(np.int32)],True,(255,190,0),1)
        label=self.cal['frame'].upper()
        if not ready:return self.draw(pic,label+'    '+status,'No stable coordinates')
        X,Y=world(self.cal,[mid])[0]
        angles=[a for _,_,a in self.history if a is not None]
        angle=square_median(angles)
        valid=len(angles)>=9 and np.percentile(np.abs((np.array(angles)-angle+45)%90-45),80)<=6
        yaw_msg='yaw estimate %+.1f deg'%angle if valid else 'yaw uncertain'
        if event=='save':
            log=self.out/'samples.csv'
            first=not log.exists()
            with log.open('a',newline='') as f:
                writer=csv.writer(f)
                if first:writer.writerow(['frame','coordinate_frame','u','v','x_mm','y_mm','yaw_estimate_deg'])
                writer.writerow([self.n,label,*mid,X,Y,angle if valid else ''])
            self.note='Saved frame '+str(self.n)
            print(self.note,label,X,Y,yaw_msg,flush=True)
        return self.draw(pic,'%s   X %.1f mm   Y %.1f mm'%(label,X,Y),yaw_msg+'  |  Click to log  |  '+(self.note if self.note.startswith('Saved') else 'Q: finish'))
    def lens_view(self,pic,event):
        if event=='undo' and self.frames:
            self.frames.pop();self.corners.pop()
        gray=cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY)
        ok,c=cv2.findChessboardCorners(gray,self.pattern,cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE | cv2.CALIB_CB_FAST_CHECK)
        if ok:
            c=cv2.cornerSubPix(gray,c,(5,5),(-1,-1),(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,30,.01))
            if event=='save':
                self.corners.append(c.copy());self.frames.append(pic.copy())
            cv2.drawChessboardCorners(pic,self.pattern,c,True)
        return self.draw(pic,'Lens: %d views   '%len(self.frames)+('READY' if ok else 'No pattern'),'Left: save   Right: undo   Q: calculate')
    def draw(self,pic,line,sub):
        strip=np.full((76,pic.shape[1],3),26,np.uint8)
        text(strip,line,10,27,(85,240,150))
        text(strip,sub,10,59,scale=.49)
        return np.vstack((pic,strip))
    def finish(self):
        if not self.n:return
        for i,im in enumerate(self.frames):
            name=ORDER[i] if self.mode=='grid' else str(i+1)
            if not cv2.imwrite(str(self.out/(name+'.png')),im):raise IOError(name)
        if self.mode=='grid':
            if len(self.points)!=9:
                print('9개 지점이 모두 저장되지 않아 보정 파일을 만들지 않았습니다.');return
            data=fit_grid(self.points,self.w,self.h,self.size,self.lens)
            e=data['check_mm']
            report='검증점 오차(mm)  '+'  '.join('%s %.2f'%(k,v) for k,v in e.items())
            report+='\n평균 %.2f mm | 최대 %.2f mm'%(np.mean(list(e.values())),max(e.values()))
            print(report)
            (self.out/'summary.txt').write_text(report+'\n',encoding='utf8')
            write(self.out/'grid.json',data)
        elif self.mode=='lens':
            if len(self.frames)<10:
                print('서로 다른 자세의 사진을 10장 이상 저장하세요.');return
            obj=np.zeros((np.prod(self.pattern),3),np.float32)
            obj[:,:2]=np.mgrid[:self.pattern[0],:self.pattern[1]].T.reshape(-1,2)*self.square
            rms,K,D,_,_=cv2.calibrateCamera([obj]*len(self.frames),self.corners,tuple(self.size),None,None)
            print('재투영 RMS (px)',rms)
            write(self.out/'lens.json',dict(size=self.size,K=K.tolist(),D=D.tolist(),rms_px=rms))
        else:
            if not (self.out/'samples.csv').exists():return
            write(self.out/'used_calibration.json',self.cal)
        archive(self.out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['grid','live','register','lens'])
    p.add_argument('--lens',action='store_true',help='Use the newest lens.json in grid mode.')
    p.add_argument('--robot',action='store_true',help='Use newest robot.json in live mode.')
    p.add_argument('--file',type=Path,help='Explicit grid or robot JSON.')
    p.add_argument('--pattern',nargs=2,type=int,default=[9,6],metavar=('COLS','ROWS'))
    p.add_argument('--source');p.add_argument('--sensor-id',type=int)
    p.add_argument('--device', choices=('0', 'cpu'), default='0')
    p.set_defaults(max_frames=0)
    args=p.parse_args()
    if args.mode=='register':
        path=args.file or latest('grid')
        cal=read(path)
        if cal['frame']!='board':sys.exit('grid.json을 선택하세요.')
        print(path,'| A-C, A-G (mm)',cal['width_mm'],cal['height_mm'])
        print('로봇 기준 +Z가 위인 경우에만 사용하세요. 좌표는 mm입니다.')
        refs=[]
        for k in 'GIA':
            xy=list(map(float,input(k+'의 로봇 기준 x_mm y_mm (공백 구분) > ').split()))
            if len(xy)!=2:sys.exit('x y 두 숫자가 필요합니다.')
            refs.append(xy)
        data=register(cal,refs)
        print('G I A 기준점 잔차(mm)',np.round(data['reference_residual_mm'],2))
        print('독립 검증용 E 예상 좌표(mm)',np.round(data['targets'][4],2))
        out=newdir('robot');write(out/'robot.json',data);archive(out);return
    import cube_v2_redfix as red
    from vision_common import (effective_inference_device, inference_environment,
                               load_config, load_model, open_source, sample_frame)
    inference_environment(args.device)
    assets = Path(__file__).resolve().parent
    config = load_config(assets / 'advanced_new.yaml', assets)
    model = load_model(config.path_for('model'), config)
    settings = config.data['inference']
    monitor = Monitor(args, red)
    capture = open_source(config, args.source, args.sensor_id)
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                raise RuntimeError('Cannot read calibration camera')
            result = model.predict(sample_frame(image, config), device=args.device,
                                   imgsz=config.data['training']['imgsz'], iou=settings['iou'],
                                   conf=settings['confidence'], max_det=settings['max_detections'],
                                   verbose=False)[0]
            effective_inference_device(model, args.device)
            cv2.imshow(WINDOW, monitor.add(result))
            if cv2.waitKey(1) & 255 in (27, ord('q'), ord('Q')):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
    monitor.finish()

if __name__=='__main__':
    main()
