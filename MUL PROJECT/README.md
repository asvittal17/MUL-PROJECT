# Illustration of Three-Step Motion Estimation on an Example Video

## 1. Introduction to Motion Estimation
Motion estimation is the process of determining motion vectors that describe the transformation from one 2D image to another; usually from adjacent frames in a video sequence. It is a key component in video compression, as it allows the encoder to exploit temporal redundancy between frames.

## 2. What is Video Compression?
Video files are naturally very large. To store or stream them efficiently, we use **Video Compression**. 
- **Spatial Redundancy:** Similarities within a single frame (compressed using techniques like DCT).
- **Temporal Redundancy:** Similarities between consecutive frames. Instead of saving every pixel of every frame, we only save the "changes" or "motion" between frames.

## 3. Block Matching Concept
In block-matching, a frame is divided into non-overlapping blocks (macroblocks), typically 16x16 pixels. For each block in the current frame, we search for the most similar block in the previous (reference) frame.
- **Matching Criteria:** We use **Sum of Absolute Differences (SAD)**.
  $$SAD = \sum_{i=1}^{N} \sum_{j=1}^{N} |C(i,j) - R(i,j)|$$
  Where $C$ is the current block and $R$ is the reference block. The lower the SAD, the better the match.

## 4. Three-Step Search (TSS) Algorithm
The TSS algorithm is a fast search method that reduces the number of computations compared to an Exhaustive Search (Full Search).

### The Steps:
1. **Step 1:** Start with a large step size (usually 4 or 8). Check 8 points around the center at this distance. Find the point with the minimum SAD.
2. **Step 2:** Move the center to the best point found in Step 1. Reduce the step size by half (e.g., from 4 to 2). Check 8 points around the new center.
3. **Step 3:** Move the center again to the best point. Reduce the step size to 1. The best match found in this final step is the motion vector.

## 5. Advantages of TSS
- **Speed:** It is significantly faster than a Full Search.
- **Efficiency:** It provides a good balance between computation time and accuracy.
- **Robustness:** It works well for most natural video sequences with smooth motion.

## 6. Applications
- **MPEG-1, MPEG-2, MPEG-4:** Used in older and modern video standards.
- **H.264 / AVC:** Modern compression standards use advanced versions of motion estimation.
- **Real-time Video Conferencing:** Where speed is more important than perfect accuracy.

---

## 7. Project Structure
- `video.mp4`: The input video file.
- `main.py`: The core Python script implementing the TSS algorithm.
- `generate_sample_video.py`: A helper script to create a test video.
- `output/output.mp4`: The final processed video with motion vectors.
- `README.md`: This report and guide.

## 8. Execution Instructions
### Prerequisites
Ensure you have Python installed. Then, install the required libraries:
```bash
pip install opencv-python numpy
```

### Steps to Run
1. **Open VS Code** and navigate to the project folder.
2. **Generate Test Video** (if you don't have one):
   ```bash
   python generate_sample_video.py
   ```
3. **Run the Motion Estimation**:
   ```bash
   python main.py
   ```
4. **View the Result**:
   Open `output/output.mp4` to see the side-by-side comparison with motion vectors.

## 9. Output Description
In the `output.mp4` video, you will see:
- **Left Side:** The original video frames.
- **Right Side:** Frames with **Green Arrows** drawn on them.
- **Observation:** The arrows represent the direction and magnitude of motion. As the square moves, the arrows will point in the direction of the square's velocity, demonstrating that the TSS algorithm has successfully detected the motion.

---
**Author:** Academic Project Submission
**Topic:** Multimedia Systems - Motion Estimation
