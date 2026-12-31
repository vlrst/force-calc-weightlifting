import cv2

capture = cv2.VideoCapture("./videos/Lu-Xiaojun-172kg-Snatch-Slow-Motion-2018-World-Weightlifting-Championships_001_1080p.mp4")

# an olympic weight plate is 450mm (0.45m) across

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
tracker = None
positions = []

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
        else:
            print("Tracking has failed")

    for i in range(1, len(positions)):
        start = (int(positions[i-1][0]), int(positions[i-1][1]))
        end = (int(positions[i][0]), int(positions[i][1]))
        cv2.line(frame, start, end, (0, 255, 0), 2)

    cv2.imshow("Tracking", frame)
    k = cv2.waitKey(30)
    if k == ord("s"):
        roi = cv2.selectROI("Tracking", frame)
        roi_x, roi_y, roi_w, roi_h = roi
        if roi_w > 0 and roi_h > 0:
            tracker = trackers[tracker_key]()
            tracker.init(frame, roi)
            scale = 0.45 / roi_h
            positions = [(roi_x + roi_w / 2, roi_y + roi_h / 2)]
            print("box height:", roi_h, "scale:", scale)
        else:
            roi = None
    elif k == ord("q"):  # close video
        break

capture.release()
cv2.destroyAllWindows()

if not positions:
    raise SystemExit("Nothing was tracked")

start_y = positions[0][1]
heights = []
for x, y in positions:
    heights.append((start_y - y) * scale)

# add 0.225 m because the bar starts that far off the floor
print(f"Standing lockout height: {max(heights) + 0.225}")