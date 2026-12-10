"""Bounded motion-region detection for comparison with a full-frame pass."""
import math


def select_motion_crop(regions, width, height, padding=.5, min_side=160, max_area=.7):
    """Return one padded xyxy crop in source pixels, or None for unusable regions."""
    candidates=[]
    for region in regions or []:
        if not isinstance(region,(list,tuple)) or len(region)!=4:
            continue
        try:x,y,w,h=map(float,region)
        except (TypeError,ValueError):continue
        if not all(math.isfinite(v) for v in (x,y,w,h)) or w<=0 or h<=0:
            continue
        cx,cy=x+w/2,y+h/2
        cw,ch=max(min_side,w*(1+2*padding)),max(min_side,h*(1+2*padding))
        x1,y1=max(0,math.floor(cx-cw/2)),max(0,math.floor(cy-ch/2))
        x2,y2=min(width,math.ceil(cx+cw/2)),min(height,math.ceil(cy+ch/2))
        if x2<=x1 or y2<=y1 or (x2-x1)*(y2-y1)>width*height*max_area:
            continue
        candidates.append((w*h,(x1,y1,x2,y2)))
    return max(candidates,key=lambda candidate:candidate[0])[1] if candidates else None


def detect_motion_crop(model, frame, crop, classes=(0, 2, 3, 5, 7)):
    """Run the same detector on the crop and map its boxes back to source pixels."""
    x1,y1,x2,y2=crop
    result=model.predict(frame[y1:y2,x1:x2],classes=list(classes),conf=.35,
                         imgsz=640,device='cpu',verbose=False)[0]
    detections=[]
    for box,confidence,cls in zip(result.boxes.xyxy,result.boxes.conf,result.boxes.cls):
        b=[float(v) for v in box]
        detections.append({'label':model.names[int(cls)],'confidence':float(confidence),
                           'box':[max(x1,min(x2,b[0]+x1)),max(y1,min(y2,b[1]+y1)),
                                  max(x1,min(x2,b[2]+x1)),max(y1,min(y2,b[3]+y1))]})
    return detections


def polygon_vertices(area):
    return list(zip(area[::2], area[1::2]))


def polygon_edges(vertices):
    return list(zip(vertices, vertices[1:] + vertices[:1]))


def _cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def _on_edge(a, b, point):
    return (abs(_cross(a, b, point)) <= 1e-12
            and all(min(u, v) <= w <= max(u, v) for u, v, w in zip(a, b, point)))


def _edges_intersect(a, b, c, d):
    return ((_cross(a, b, c) * _cross(a, b, d) < 0 and _cross(c, d, a) * _cross(c, d, b) < 0)
            or _on_edge(a, b, c) or _on_edge(a, b, d)
            or _on_edge(c, d, a) or _on_edge(c, d, b))


def validate_priority_areas(areas, max_areas):
    """Accept legacy rectangles and simple polygons with normalized vertices."""
    from motion_difference import FrameDifferenceMotion
    if not isinstance(areas, list) or len(areas) > max_areas:
        raise ValueError(f"Draw up to {max_areas} priority areas.")
    for area in areas:
        if not isinstance(area, list):
            raise ValueError("Invalid priority area.")
        if len(area) == 4:
            FrameDifferenceMotion.validate_exclusions([area])
            continue
        if not 6 <= len(area) <= 24 or len(area) % 2 or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1
            for value in area
        ):
            raise ValueError("Use 3 to 12 corners inside the camera view.")
        vertices = polygon_vertices(area)
        edges = polygon_edges(vertices)
        if len(set(vertices)) != len(vertices) or abs(sum(_cross((0, 0), a, b) for a, b in edges)) <= 1e-8:
            raise ValueError("The priority area must enclose a region with distinct corners.")
        for index, (a, b) in enumerate(edges):
            c = vertices[(index+2) % len(vertices)]
            if _on_edge(a, b, c) or _on_edge(b, c, a):
                raise ValueError("Move overlapping priority area edges apart.")
            for other in range(index+2, len(edges)):
                if (index, other) != (0, len(edges)-1) and _edges_intersect(a, b, *edges[other]):
                    raise ValueError("Move priority area corners so edges do not cross.")


def _point_in_polygon(x, y, edges):
    inside = False
    for a, b in edges:
        if _on_edge(a, b, (x, y)):
            return True
        if (a[1] > y) != (b[1] > y) and x < a[0] + (y-a[1])*(b[0]-a[0])/(b[1]-a[1]):
            inside = not inside
    return inside


def people_in_area(detections, frame_shape, area):
    """Use the bottom-center of each person box as its position on the ground."""
    height, width = frame_shape[:2]
    edges = polygon_edges(polygon_vertices(area)) if len(area) != 4 else None
    people = []
    for person in detections:
        if person['label'] != 'person':
            continue
        x1, y1, x2, y2 = person['box']
        if x1 >= x2 or y1 >= y2:
            continue
        foot_x = (x1+x2)/2
        if edges is None:
            left, top, w, h = (area[0]*width, area[1]*height, area[2]*width, area[3]*height)
            inside = left <= foot_x < left+w and top <= y2 < top+h
        else:
            inside = _point_in_polygon(foot_x/width, y2/height, edges)
        if inside:
            people.append(person)
    return people


def merge_scene_detections(full_detections, crop_detections, overlap_threshold=.5):
    """Combine same-frame results while suppressing overlapping duplicate boxes."""
    vehicles={'car','bus','truck','motorcycle'}
    def category(item):
        return 'vehicle' if item['label'] in vehicles else item['label']
    def iou(a,b):
        x1,y1=max(a[0],b[0]),max(a[1],b[1]);x2,y2=min(a[2],b[2]),min(a[3],b[3])
        inter=max(0,x2-x1)*max(0,y2-y1)
        union=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-inter
        return inter/union if union else 0
    candidates=sorted(full_detections+crop_detections,key=lambda d:d['confidence'],reverse=True)
    merged=[]
    for detection in candidates:
        if not any(category(detection)==category(existing) and iou(detection['box'],existing['box'])>=overlap_threshold for existing in merged):
            merged.append(detection)
    return merged
