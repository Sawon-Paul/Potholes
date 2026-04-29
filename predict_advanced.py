import cv2
import os
import time
from ultralytics import YOLO

def main():
    # 1. Interactive Menu
    print("\n" + "="*50)
    print("🚦 RTX 3080 POTHOLE DETECTOR 🚦")
    print("="*50)
    print("Select your video source:")
    print("  1. Live Webcam")
    print("  2. Pre-recorded Video File")
    
    choice = input("\nEnter 1 or 2: ").strip()

    if choice == '1':
        source = 0  # 0 is the default ID for your primary webcam
        output_name = "webcam_recording.mp4"
    elif choice == '2':
        video_name = input("Enter the full name of your video (e.g., test.mp4): ").strip()
        if not os.path.exists(video_name):
            print(f"\n❌ Error: '{video_name}' not found in the current folder.")
            return
        source = video_name
        # Create a dynamic output name based on the input file
        output_name = f"processed_{os.path.basename(video_name)}"
    else:
        print("❌ Invalid choice. Please run the script again and enter 1 or 2.")
        return

    # 2. Load the Model
    model_path = 'pothole_best_model.pt'
    if not os.path.exists(model_path):
        print(f"\n❌ Model not found at {model_path}. Please check your paths.")
        return
        
    print("\n🧠 Loading custom YOLOv8 model...")
    model = YOLO(model_path)

    # 3. Setup Video Capture
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("❌ Error: Could not open the video source.")
        return

    # Grab video properties to setup the VideoWriter
    # We need the exact width, height, and original FPS to save it correctly
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    
    # If the webcam doesn't report an FPS, default to 30
    if original_fps == 0 or original_fps is None:
        original_fps = 30.0

    # 4. Setup Video Writer (This is what saves the video)
    print(f"\n💾 Output will be saved as: {output_name}")
    # 'mp4v' is the standard codec for .mp4 files in OpenCV
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(output_name, fourcc, original_fps, (frame_width, frame_height))

    print("\n🎥 Processing started. Press 'q' on the video window to stop early.")

    # 5. Process Frame by Frame
    while cap.isOpened():
        success, frame = cap.read()
        
        if success:
            start_time = time.time()

            # Run YOLOv8 tracking (verbose=False keeps your terminal clean)
            results = model.predict(frame, conf=0.5, verbose=False)

            # Draw the bounding boxes and labels on the frame
            annotated_frame = results[0].plot()

            # Calculate processing FPS
            processing_time = time.time() - start_time
            # Avoid division by zero
            fps = 1.0 / processing_time if processing_time > 0 else 0 
            
            # Draw the FPS counter on the top left corner
            cv2.putText(annotated_frame, f"FPS: {int(fps)}", (20, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

            # SAVE the annotated frame to our new output video file
            out.write(annotated_frame)

            # DISPLAY the live feed on your screen
            cv2.imshow("Pothole Detection - Press 'q' to quit", annotated_frame)

            # Listen for the 'q' key to stop the script manually
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\n🛑 Stopped by user.")
                break
        else:
            print("\n✅ Reached the end of the video stream.")
            break

    # 6. Clean Up and Save
    print(f"\n📁 Saving video to {output_name}...")
    cap.release()
    out.release() # CRITICAL: This finalizes and saves the .mp4 file
    cv2.destroyAllWindows()
    print("✨ Process complete!")

if __name__ == '__main__':
    main()