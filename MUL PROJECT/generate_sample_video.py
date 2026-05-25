import cv2  # Import OpenCV for video file generation
import numpy as np  # Import NumPy for frame (image matrix) creation

def generate_sample_video(filename='video.mp4', width=640, height=480, frames=200):
    """
    Generates a synthetic test video with multiple moving shapes to test motion estimation.
    """
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Define the codec for MP4 video
    # Initialize the video writer with filename, codec, FPS (20), and resolution
    out = cv2.VideoWriter(filename, fourcc, 20.0, (width, height))

    # Define list of moving objects: [x_pos, y_pos, size, x_velocity, y_velocity, shape_type, bgr_color]
    objects = [
        [100, 100, 60, 5, 4, 'rect', (0, 0, 255)],    # Red Square: fast moving
        [400, 300, 40, -6, -3, 'rect', (255, 0, 0)],  # Blue Square: moving diagonally up
        [300, 100, 30, 4, -5, 'circle', (0, 255, 0)], # Green Circle: small and fast
        [500, 400, 45, -3, 6, 'rect', (0, 255, 255)]  # Yellow Square: moving downwards
    ]

    for i in range(frames):  # Loop to generate each individual frame
        # Create a blank black frame (height x width x 3 color channels)
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # --- Generate a subtle moving background grid ---
        offset = (i * 2) % 50  # Calculate shifting offset to make the grid appear moving
        for g in range(offset, width, 50):  # Draw vertical grid lines
            cv2.line(frame, (g, 0), (g, height), (15, 15, 15), 1)
        for g in range(offset, height, 50):  # Draw horizontal grid lines
            cv2.line(frame, (0, g), (width, g), (15, 15, 15), 1)
        
        # --- Draw and Update each object ---
        for obj in objects:
            x, y, size, dx, dy, shape, color = obj  # Unpack object properties
            
            if shape == 'rect':  # If the object is a rectangle (square)
                # Draw the filled rectangle with the assigned color
                cv2.rectangle(frame, (int(x), int(y)), (int(x + size), int(y + size)), color, -1)
                # Draw a white border around the rectangle for better visibility
                cv2.rectangle(frame, (int(x), int(y)), (int(x + size), int(y + size)), (255, 255, 255), 1)
            else:  # If the object is a circle
                # Draw the filled circle
                cv2.circle(frame, (int(x), int(y)), size, color, -1)
                # Draw a white border around the circle
                cv2.circle(frame, (int(x), int(y)), size, (255, 255, 255), 1)
            
            # Update position for the next frame based on velocity (dx, dy)
            obj[0] += dx
            obj[1] += dy
            
            # --- Collision Detection (Bouncing off walls) ---
            # If the object hits the left or right edge, reverse horizontal velocity
            if obj[0] <= 0 or obj[0] + size >= width: obj[3] *= -1
            # If the object hits the top or bottom edge, reverse vertical velocity
            if obj[1] <= 0 or obj[1] + size >= height: obj[4] *= -1

        out.write(frame)  # Write the generated frame into the video file

    out.release()  # Finalize the video file and release resources
    print(f"Generated Advanced Test Video: {filename}")  # Notify user of completion

if __name__ == "__main__":
    generate_sample_video()  # Execute the video generation if script is run directly
