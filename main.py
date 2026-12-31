import cv2
from ultralytics import YOLO
import matplotlib.pyplot as plt
BEST_PT = "runs/barbelltracking-6cvyy/detect/train/weights/best.pt"
model = YOLO(BEST_PT)

capture = cv2.VideoCapture("./videos/Lu-Xiaojun-172kg-Snatch-Slow-Motion-2018-World-Weightlifting-Championships_001_1080p.mp4")

#print(cv2.__version__)

# an olympic weight plate is 450mm tall (17.72 inches) -> 0.45m

# Liu Xiaojun's height is 5 feet 8 inches (1.72) so his standing lockout should be around 2.05 meters

print(YOLO(BEST_PT).names)

trackers = {

   "csrt" : cv2.legacy.TrackerCSRT.create,
   "mosse" : cv2.legacy.TrackerMOSSE.create,
   "kcf" : cv2.legacy.TrackerKCF.create,
   "medianflow" : cv2.legacy.TrackerMedianFlow.create,
   "mil" : cv2.legacy.TrackerMIL.create,
   "tld" : cv2.legacy.TrackerTLD.create,
   "boosting" : cv2.legacy.TrackerBoosting.create
}

tracker_key = "csrt"
scale = None
roi = None
tracker = trackers[tracker_key]()
positions = []

ok, frame = capture.read()
frame = cv2.resize(frame, (960, 540))
boxes = model(frame)[0].boxes

if len(boxes) > 0:
    best = boxes.conf.argmax()
    x1, y1, x2, y2 = boxes.xyxy[best].tolist()
    roi = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
    tracker.init(frame, roi)
    scale = 0.45 / roi[3]
    positions.append((roi[0] + roi[2] / 2, roi[1] + roi[3] / 2))
    print("Detected box height:", roi[3])
else:
    print("No plate found, press s to select it")

cv2.namedWindow("Tracking")
cv2.moveWindow("Tracking", 0, 0)

# plt

print(plt.style.available)
plt.style.use('dark_background')
plt.ion() # do not block video

fig, ax = plt.subplots()
line, = ax.plot([], [])
ax.set_xlabel("Frame")
ax.set_ylabel("Height above start (m)")
plt.show()
x_plots = [] 
y_plots = []



while 1:

    frame = capture.read()[1]
    if frame is None:
        break 
    
    frame = cv2.resize(frame, (960, 540))


    if roi is not None:
        success, box = tracker.update(frame)

    if success:
        x, y, w, h = [int(c) for c in box]
        center_x = x + w / 2
        center_y = y + h / 2
        positions.append((center_x, center_y))
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        #if len(positions) % 2 == 0:      # update every 2 frames 
        start_y = positions[0][1]
        heights = [(start_y - py) * scale for px, py in positions]
        line.set_data(range(len(heights)), heights)
        ax.relim()
        ax.autoscale_view()
        plt.pause(0.001)

    else:
        print("Tracking has failed")

    for i in range(1, len(positions)):
        start = (int(positions[i-1][0]), int(positions[i-1][1]))
        end = (int(positions[i][0]), int(positions[i][1]))
        cv2.line(frame, start, end, (0, 255, 0), 2)

    cv2.imshow("Tracking", frame)
    k = cv2.waitKey(30)
    if k == ord("s"):
        roi =  cv2.selectROI("Tracking", frame)
        roi_x, roi_y, roi_w, roi_h = roi 
        tracker.init(frame, roi)
        scale = 0.45 / roi_h # 0.45m per olympic plate
        positions = [] 
        print(scale)
    elif k == ord("q"): # close video 
        break
    
plt.ioff() # keep the window open after the video ends
plt.show() 

if not positions:
    raise SystemExit("Nothing was tracked")    

start_y = positions[0][1]
heights = []
for x, y in positions:
    heights.append((start_y-y) * scale)
    print(x, (start_y-y)*scale)
    #print(x, y)

print(f"Standing lockout height: {max(heights)+0.225}") # add 0.225m because the plates are 0.450m tall and the distance from the bar to the ground is 0.225m
capture.release()
cv2.destroyAllWindows()
