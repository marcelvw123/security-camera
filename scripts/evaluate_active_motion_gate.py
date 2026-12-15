"""Replay the actual motion-first inference function; never sends alerts."""
import argparse, json
from pathlib import Path
import cv2
from ultralytics import YOLO
from motion_difference import FrameDifferenceMotion
from object_detection import process_motion_frame


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();model=YOLO('models/yolo11n.pt');results=[]
    for case in json.loads(args.manifest.read_text())['cases']:
        cap=cv2.VideoCapture(case['path']);fps=cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or fps<=0:raise RuntimeError('Cannot open '+case['path'])
        length=min(cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps,case.get('max_seconds',10**6))
        sens=case.get('sensitivity',3)
        motion=FrameDifferenceMotion(pixel_threshold=20 if sens==1 else 15,min_area=max(1,int(200*5/sens)),exclusions=case.get('exclusions',[]))
        samples=[]
        for i in range(int(length*2)):
            t=i*.5;cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,frame=cap.read()
            if not ok:break
            regions=motion.observe(frame,t)
            if t<5 or not regions:continue
            detections,details=process_motion_frame(model,frame,regions)
            qualified=details['full_frame_detections']
            if qualified:
                samples.append({'seconds':t,'detections':qualified,'scene_labels':[d[0] for d in detections]})
        cap.release()
        record={'name':case['name'],'replayed_seconds':length,'qualified_frames':samples}
        results.append(record)
        print(json.dumps({'name':case['name'],'qualified_frames':len(samples),
                          'detected_labels':sorted({d['label'] for sample in samples for d in sample['detections']})}),flush=True)
    args.output.write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':main()
