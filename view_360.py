import cv2

# Use the correct device ID for the Insta360 X5
cap = cv2.VideoCapture(2)  # For Ubuntu, use the correct video device ID (e.g., 2)

if not cap.isOpened():
    print("Error: Could not open Insta360 X5 camera.")
    exit()

# Set resolution and frame rate (assuming the camera supports these settings)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2880)  # Set to 2880x1440 resolution
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1440)
cap.set(cv2.CAP_PROP_FPS, 60)  # Assuming 60 FPS is supported

# Verify the settings
actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
actual_fps = cap.get(cv2.CAP_PROP_FPS)

print(f"Actual resolution: {int(actual_width)}x{int(actual_height)}")
print(f"FPS: {actual_fps}")

print("Press 'q' to quit.")
print("Expecting 2880x1440 frame size from Insta360 X5.")

# Create the display window once before the loop
cv2.namedWindow("Insta360 X5 - 360° Equirectangular View", cv2.WINDOW_NORMAL)

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Error: Can't receive frame (stream end?). Retrying...")
        continue

    # Show the current frame shape (width × height)
    print(f"Frame shape: {frame.shape}", end="\r")

    # Display the full equirectangular image
    cv2.imshow("Insta360 X5 - 360° Equirectangular View", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the capture and close all windows
cap.release()
cv2.destroyAllWindows()
