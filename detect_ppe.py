"""
PPE Detection - apni trained model (ppe_best.pt) ko video par chalane ke liye

Folder (jahan ye file rakhi hai) mein ye hona chahiye:
    detect_ppe.py
    ppe_best.pt                    <- Colab se download ki hui model
    combined_video_v2 (1).avi      <- test video (ya 'videos' folder mein kai videos)

Chalane ke liye (terminal mein):
    python detect_ppe.py                          -> pehli video / 'videos' folder ki sab videos
    python detect_ppe.py --source "naam.avi"      -> koi ek video
    python detect_ppe.py --source 0               -> live webcam
Result: 'results' folder mein <video>_detected.mp4
Window mein dekhte waqt band karne ke liye:  q
"""
import os
import sys
import time
import argparse
from collections import Counter

# ---------------- Settings ----------------
MODEL_PATH = "ppe_best.pt"
CONF = 0.25               # confidence: kam = zyada detections, zyada = sirf pakki wali
IMGSZ = 640
SHOW_LIVE = True          # detect hote waqt window mein dikhao
SAVE_VIDEO = True
SKIP_FRAMES = 0           # tez karne ke liye: 1 = har doosra frame process (baqi par pichla box)
VIDEOS_DIR = "videos"
RESULTS_DIR = "results"
# ------------------------------------------

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv")


def collect_sources(arg):
    if arg is not None:
        return [int(arg)] if str(arg).isdigit() else [arg]
    found = []
    if os.path.isdir(VIDEOS_DIR):
        found += [os.path.join(VIDEOS_DIR, f) for f in sorted(os.listdir(VIDEOS_DIR)) if f.lower().endswith(VIDEO_EXT)]
    if not found:                                    # videos folder khali ho to is folder ki videos
        found += [f for f in sorted(os.listdir(".")) if f.lower().endswith(VIDEO_EXT)]
    return found

def mark_unprotected(img, res, names, overlap_thr=0.5):
    import cv2
    persons, coats = [], []
    for box, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy()):
        n = names[int(c)].lower()
        if n == "person":
            persons.append(box)
        elif "lab coat" in n or "labcoat" in n:
            coats.append(box)

    unprotected = 0
    for px1, py1, px2, py2 in persons:
        p_area = max(1, (px2 - px1) * (py2 - py1))
        covered = 0
        for cx1, cy1, cx2, cy2 in coats:
            iw = min(px2, cx2) - max(px1, cx1)
            ih = min(py2, cy2) - max(py1, cy1)
            if iw > 0 and ih > 0:
                covered = max(covered, (iw * ih) / p_area)   # person ka kitna hissa coat ke andar hai
        if covered < overlap_thr:
            unprotected += 1
            cv2.rectangle(img, (int(px1), int(py1)), (int(px2), int(py2)), (0, 0, 255), 4)
            cv2.putText(img, "UNPROTECTED", (int(px1), max(25, int(py1) - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3, cv2.LINE_AA)
    return unprotected
def draw_counts(img, counts):
    import cv2
    lines = ["Detected:"] + [f"{k}: {v}" for k, v in sorted(counts.items())] if counts else ["No detections"]
    h = 12 + 20 * len(lines)
    w = 230
    roi = img[8:8 + h, 8:8 + w]
    dark = roi.copy()
    dark[:] = (0, 0, 0)
    img[8:8 + h, 8:8 + w] = cv2.addWeighted(dark, 0.6, roi, 0.4, 0)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (16, 28 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    import cv2
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="video ka naam/path, ya 0 = webcam")
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--no-show", action="store_true", help="window na dikhao (sirf save)")
    args = ap.parse_args()

    if not os.path.exists(MODEL_PATH):
        print(f"Model nahi mili: {MODEL_PATH}\nColab se best.pt download karke is folder mein rakhein aur naam '{MODEL_PATH}' rakhein.")
        return
    sources = collect_sources(args.source)
    if not sources:
        print("Koi video nahi mili. Video isi folder mein ya 'videos' folder mein rakhein, ya --source se path dein.")
        return

    model = YOLO(MODEL_PATH)
    print("Model ki classes:", model.names)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    show = SHOW_LIVE and not args.no_show

    for si, src in enumerate(sources, 1):
        is_cam = isinstance(src, int)
        cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if (is_cam and os.name == "nt") else cv2.VideoCapture(src)
        if not cap.isOpened():
            print("Khul nahi saki:", src)
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_cam else 0
        name = "webcam" if is_cam else os.path.splitext(os.path.basename(str(src)))[0]
        dst = os.path.join(RESULTS_DIR, f"{name}_detected.mp4")
        writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if SAVE_VIDEO else None
        print(f"\n[{si}/{len(sources)}] {src}")

        n, last_plot, last_counts, t0 = 0, None, Counter(), time.time()
        total_counts = Counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if SKIP_FRAMES and n % (SKIP_FRAMES + 1) != 0 and last_plot is not None:
                out = frame.copy()
                # purane boxes nahi, sirf frame; counts purane hi dikhte hain
            else:
                res = model(frame, conf=args.conf, imgsz=IMGSZ, verbose=False)[0]
                out = res.plot()
                mark_unprotected(out, res, model.names)
                last_counts = Counter(model.names[int(c)] for c in res.boxes.cls.cpu().numpy()) if res.boxes is not None and len(res.boxes) else Counter()
                total_counts.update(last_counts.keys())
                last_plot = True
            draw_counts(out, last_counts)
            if writer is not None:
                writer.write(out)
            n += 1
            if show:
                cv2.imshow("PPE Detection (q = band)", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if n % 100 == 0:
                print(f"    frame {n}/{total or '?'}  ({n / (time.time() - t0):.1f} fps)")

        cap.release()
        if writer is not None:
            writer.release()
            print(f"    Saved: {dst}")
        if total_counts:
            print("    Kin frames mein kya mila:", dict(total_counts))
        else:
            print("    Kisi frame mein koi detection nahi mili (conf kam karke dekhein: --conf 0.1)")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
