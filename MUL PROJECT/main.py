import cv2  # Import OpenCV for video processing tasks
import numpy as np  # Import NumPy for efficient numerical and matrix operations
import os  # Import os for directory and path management
import time  # Import time to measure execution performance

# --- Configuration Constants ---
INPUT_VIDEO = 'video.mp4'  # Name of the source video file to analyze
OUTPUT_VIDEO = 'output/output.mp4'  # Path where the final processed video will be saved
BLOCK_SIZE = 16  # Size of each macroblock (16x16 pixels) used for motion estimation
FRAME_LIMIT = 200  # Maximum number of frames to process from the input video
STEP_SIZE_INITIAL = 4  # The starting search step size for the Three-Step Search algorithm
SEARCH_RANGE = 7  # The equivalent search range if we were using Full Search (for stats)

def calculate_psnr(img1, img2):
    """Calculates Peak Signal-to-Noise Ratio to measure reconstruction quality."""
    mse = np.mean((img1 - img2) ** 2)  # Calculate Mean Squared Error between two images
    if mse == 0: return 100  # If images are identical, return a high PSNR value of 100dB
    # PSNR formula: 20 * log10(MAX_PIXEL_VALUE / sqrt(MSE))
    return 20 * np.log10(255.0 / np.sqrt(mse))

def three_step_search(curr_block, ref_frame, start_x, start_y, h, w):
    """Implements the Three-Step Search (TSS) algorithm for block matching."""
    best_x, best_y = start_x, start_y  # Initialize the best matching position to the current block location
    # Calculate initial SAD (Sum of Absolute Differences) at the starting position
    min_sad = np.sum(np.abs(curr_block - ref_frame[start_y:start_y+BLOCK_SIZE, start_x:start_x+BLOCK_SIZE]))
    
    step = STEP_SIZE_INITIAL  # Start with the initial large step size (e.g., 4)
    points_checked = 1  # Keep track of how many search points were evaluated for efficiency stats
    
    while step >= 1:  # Continue searching until the step size is reduced below 1
        search_best_x, search_best_y = best_x, best_y  # Store the best position found in the current step
        # Loop through 8 surrounding points in a grid based on the current step size
        for dy in [-step, 0, step]:
            for dx in [-step, 0, step]:
                if dx == 0 and dy == 0: continue  # Skip the center point as it was already checked
                nx, ny = best_x + dx, best_y + dy  # Calculate the coordinates of the new search point
                # Ensure the search point is within the frame boundaries
                if 0 <= nx <= w - BLOCK_SIZE and 0 <= ny <= h - BLOCK_SIZE:
                    points_checked += 1  # Increment the counter for points evaluated
                    # Calculate SAD for the block at the new candidate position in the reference frame
                    sad = np.sum(np.abs(curr_block - ref_frame[ny:ny+BLOCK_SIZE, nx:nx+BLOCK_SIZE]))
                    if sad < min_sad:  # If this point has a lower SAD, it's a better match
                        min_sad = sad  # Update the minimum SAD found so far
                        search_best_x, search_best_y = nx, ny  # Update the best local position
        best_x, best_y = search_best_x, search_best_y  # Move the center of the search to the best local point
        step //= 2  # Halve the step size for the next iteration (4 -> 2 -> 1)
    return best_x, best_y, points_checked  # Return the best motion vector and count of points checked

def process_video():
    """Main function to process the video using TSS motion estimation."""
    cap = cv2.VideoCapture(INPUT_VIDEO)  # Open the input video file
    if not cap.isOpened():  # Check if the video file was opened successfully
        print(f"Error: Could not open {INPUT_VIDEO}")
        return
    
    # Retrieve video properties: width, height, and Frames Per Second
    width, height = int(cap.get(3)), int(cap.get(4))
    fps = cap.get(5)
    # Determine the total frames to process, capped by FRAME_LIMIT
    total_frames = min(int(cap.get(7)), FRAME_LIMIT)
    # Initialize the video writer to save the result (4x larger layout: 2 widths x 2 heights)
    out = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width * 2, height * 2))

    ret, prev_frame = cap.read()  # Read the first frame of the video
    if not ret: return  # Exit if the first frame couldn't be read
    # Convert the first frame to grayscale and cast to int32 for high-precision SAD calculation
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY).astype(np.int32)
    
    # Calculate how many points a Full Search would check for comparison
    full_search_points_per_block = (2 * SEARCH_RANGE + 1) ** 2
    
    print(f"Processing Motion Estimation (TSS) -> {OUTPUT_VIDEO}")
    start_time = time.time()  # Record start time for performance tracking
    all_stats = []  # List to store metrics for every frame for JSON export
    
    for f in range(total_frames - 1):  # Loop through each frame of the video
        ret, curr_frame = cap.read()  # Read the next (current) frame
        if not ret: break  # Break the loop if the video ends prematurely
        # Convert the current frame to grayscale efficiently using NumPy mean
        curr_gray = curr_frame.astype(np.int32).mean(axis=2) 
        vector_view = curr_frame.copy()  # Create a copy of the current frame to draw motion arrows
        # Initialize an empty frame to hold the motion-compensated prediction
        pred_frame = np.zeros_like(curr_gray, dtype=np.uint8)
        
        total_points_tss = 0  # Total TSS points checked in this entire frame
        total_blocks = 0  # Count of blocks processed in the frame

        # Loop through the frame in steps of BLOCK_SIZE (e.g., 16 pixels)
        for y in range(0, height - BLOCK_SIZE + 1, BLOCK_SIZE):
            for x in range(0, width - BLOCK_SIZE + 1, BLOCK_SIZE):
                # Execute Three-Step Search for the current block against the previous frame
                bx, by, pts = three_step_search(curr_gray[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE], prev_gray, x, y, height, width)
                # Reconstruct the predicted block using the found motion vector
                pred_frame[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE] = prev_gray[by:by+BLOCK_SIZE, bx:bx+BLOCK_SIZE].astype(np.uint8)
                total_points_tss += pts  # Accumulate search points
                total_blocks += 1  # Increment block count
                dx, dy = bx - x, by - y  # Calculate the displacement (Motion Vector)
                if dx != 0 or dy != 0:  # If there is motion, draw an arrow indicating direction
                    # Draw a green arrow from the block center to its predicted position
                    cv2.arrowedLine(vector_view, (x+8, y+8), (x+8+dx*2, y+8+dy*2), (0, 255, 0), 1, tipLength=0.4)

        # Calculate the residual (error) frame: difference between current and predicted frame
        residual = cv2.absdiff(curr_gray.astype(np.uint8), pred_frame)
        # Apply a "HOT" colormap to the residual to visualize prediction errors clearly
        residual_color = cv2.applyColorMap(residual, cv2.COLORMAP_HOT)
        # Calculate PSNR for this frame to quantify quality
        psnr_val = calculate_psnr(curr_gray.astype(np.uint8), pred_frame)
        
        # Calculate Search Efficiency: percentage of points saved compared to Full Search
        total_full_search_pts = total_blocks * full_search_points_per_block
        efficiency = (1 - (total_points_tss / total_full_search_pts)) * 100
        # Calculate Data Reduction: how much similarity exists between frames
        reduction = (1 - (np.mean(residual) / 128)) * 100

        # Store metrics in the all_stats list
        all_stats.append({
            'frame': f,
            'psnr': float(psnr_val),
            'efficiency': float(efficiency),
            'reduction': float(reduction)
        })

        # Assemble the 2x2 layout: Top Left=Original, Top Right=Vectors, Bottom Left=Predicted, Bottom Right=Residual
        top = np.hstack((curr_frame, vector_view))
        bottom = np.hstack((cv2.cvtColor(pred_frame, cv2.COLOR_GRAY2BGR), residual_color))
        combined = np.vstack((top, bottom))

        # Create a semi-transparent dashboard overlay for real-time stats
        overlay = combined.copy()
        cv2.rectangle(overlay, (width-220, height-100), (width+220, height+110), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.7, combined, 0.3, 0, combined)
        
        fnt = cv2.FONT_HERSHEY_SIMPLEX  # Define font for the dashboard text
        # Draw the dashboard labels and calculated metrics onto the frame
        cv2.putText(combined, "TSS DASHBOARD", (width-90, height-70), fnt, 0.7, (255,255,255), 2)
        cv2.putText(combined, f"PSNR: {psnr_val:.2f} dB", (width-180, height-30), fnt, 0.6, (0, 255, 255), 1)
        cv2.putText(combined, f"Efficiency: {efficiency:.1f}%", (width-180, height), fnt, 0.6, (0, 255, 0), 1)
        cv2.putText(combined, f"Data Reduc: ~{reduction:.1f}%", (width-180, height+30), fnt, 0.6, (255, 100, 255), 1)
        cv2.putText(combined, f"Points: {total_points_tss}/{total_full_search_pts}", (width-180, height+60), fnt, 0.5, (200, 200, 200), 1)
        cv2.putText(combined, f"FRAME: {f+1}", (width-40, height+95), fnt, 0.5, (255,255,255), 1)

        out.write(combined)  # Write the processed combined frame to the output video
        cv2.imwrite(f"frames/frame_{f:04d}.jpg", combined)  # Save each frame as a separate image file
        
        prev_gray = curr_gray  # Update previous frame for the next iteration
        if (f+1) % 10 == 0:  # Print progress update every 10 frames
            print(f"Progress: {int((f+1)/total_frames*100)}% | Elapsed: {time.time()-start_time:.1f}s")

    cap.release()  # Release the input video capture
    out.release()  # Finalize and close the output video writer
    
    import json  # Import JSON to save statistics
    # Write all collected frame statistics to a JSON file for future analysis
    with open('output/stats.json', 'w') as f_out:
        json.dump(all_stats, f_out)
    
    # Print final completion message with total processing time
    print(f"\nFinalized: {OUTPUT_VIDEO} in {time.time()-start_time:.1f}s")

if __name__ == "__main__":
    # Ensure the output directory exists before starting
    if not os.path.exists('output'): os.makedirs('output')
    process_video()  # Start the video processing pipeline
