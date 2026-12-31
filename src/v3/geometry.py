"""Image-only volume continuity; no ground-truth argument is accepted."""
import math

def adjacent_indices(z,n):
    if n<1 or not 0<=z<n:raise ValueError("Invalid slice")
    return max(0,z-1),z,min(n-1,z+1)

def area(b):
    if b is None:return 0.
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])

def box_iou(a,b):
    if a is None or b is None:return 0.
    inter=area((max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])))
    return inter/(area(a)+area(b)-inter) if area(a)+area(b)>inter else 0.

def recover_boxes(boxes, confidence, weak_boxes, *, min_conf=.25, neighbor_iou=.35, min_weak_iou=.2):
    """Recover only a single interior gap bounded by compatible detections and image evidence.
    Never extrapolate at volume boundaries or invent a box for confident background."""
    if not (len(boxes)==len(confidence)==len(weak_boxes)):raise ValueError("Inconsistent volume")
    out=list(boxes);status=["detected" if b is not None else "absent_or_unreliable" for b in boxes]
    for z in range(1,len(boxes)-1):
        a,b=boxes[z-1],boxes[z+1]
        if boxes[z] is not None or not math.isfinite(confidence[z]) or confidence[z]<min_conf:continue
        if a is None or b is None or box_iou(a,b)<neighbor_iou:continue
        c=tuple(round((x+y)/2) for x,y in zip(a,b))
        if area(c)>0 and box_iou(c,weak_boxes[z])>=min_weak_iou:
            out[z]=c;status[z]="recovered_uncertain"
    return out,status
