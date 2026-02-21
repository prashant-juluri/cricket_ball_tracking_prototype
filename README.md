# Cricket Ball Tracking Prototype

This project demonstrates a lightweight prototype for tracking a cricket ball trajectory from a single camera using YOLOv8 object detection.  
The goal was to simulate a simplified version of Hawk-Eye style tracking using accessible tools, while addressing practical challenges such as background noise, false positives, and limited hardware.

This is a proof-of-concept pipeline designed to demonstrate computer-vision thinking, product judgement, and practical engineering trade-offs.

---

## TL;DR for Recruiters: Demo Output

Running the script generates three files:

- **output_video.mp4** – Ball detection with bounding boxes  
- **positions.csv** – Detected ball coordinates per frame  
- **scatter.png** – Visualised ball trajectory  

These outputs are included in the repository for quick review in the "sample_results" folder for your perusal

---

## Problem

Track the trajectory of a cricket ball using:

- Single consumer-grade camera
- Real practice environment (nets, cones, players)
- No specialised calibration

---

## Approach

1. Manual ROI selection around pitch
2. Ball detection using YOLOv8
3. Save detections to CSV
4. Plot raw trajectory points
5. Render output video with bounding box
6. Save Trajectory plot as png

--- 

## Challenges Faced

1. Background cones detected as sports balls
2. Low contrast between turf and ball
3. Motion blur in normal-speed video
4. False positives from cones in frame
5. CPU-only performance limitations

## Solutions Implemented

1. ROI cropping
2. Confidence tuning
3. Frame skipping

---

## 📊 Results

- Output video shows ball detection frame-by-frame
- positions.csv contains detected coordinates
- Scatter plot shows the trajectory including bounce and is saved as a png to the root folder

These results were generated using a throw-down cricket video recorded locally.

---

## ⚠️ Limitations

This prototype intentionally avoids complex processing. The following points have been scoped out for this prototype:

- Multi-camera calibration
- Physics-based trajectory fitting
- Bounce prediction
- Spin estimation
- Occlusion handling

Real systems like Hawk-Eye use calibrated multi-camera setups.

---

## 🛠 How to Run

```bash
git clone <repo>
cd cricket_ball_tracking_prototype

python3 -m venv venv
source venv/bin/activate

pip install ultralytics opencv-python matplotlib
python3 detect_ball_with_roi_and_render.py
```

## Instructions During Run

1. Drag ROI around the cricket pitch
2. Press ENTER to Continue, C to Cancel
3. Wait for processing to complete
4. The three output files (output video, CSV coordinates and Scatter plot) will be generated in the project's root folder

---

## How a Production Hawk-Eye System Would Improve This

A production system would likely use:

- Multiple calibrated high-speed cameras
- Lens distortion correction
- 3D triangulation
- Physics modelling of bounce and spin
- Real-time GPU inference
- Dedicated ball-tracking neural networks

This prototype focuses on pipeline thinking rather than production accuracy.

## 🙋 About Me

I am a Product Manager with experience building technically complex platforms, including:

- Ozone.one – CI/CD platform for Kubernetes environments
- OpenFX – Technical Product Consultant on AWS infrastructure platform

This prototype was built to demonstrate my interest in sports technology and my ability to prototype computer-vision-driven products end-to-end.

## Contact

Prashant Juluri
LinkedIn: https://www.linkedin.com/in/prashantjuluri/
Email: prashant.juluri@gmail.com
