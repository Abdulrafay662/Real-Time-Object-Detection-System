import cv2
from ultralytics import YOLO

def run_object_detection():
    print("Loading YOLOv8 model...")
    # Load the lightweight pre-trained YOLOv8 nano model
    model = YOLO('yolov8n.pt')

    # Path to your test image (or provide a path to your own image file)
    image_path = 'test_image.jpg'
    
    print(f"Running detection on {image_path}...")
    # Perform object detection
    results = model(image_path)

    # Process and display results using OpenCV
    for r in results:
        annotated_image = r.plot() # Draws bounding boxes and labels
        
        # Save the output image
        output_path = 'detected_output.jpg'
        cv2.imwrite(output_path, annotated_image)
        print(f"Detection complete! Output saved successfully as '{output_path}'.")

        # Optional: Uncomment the line below if running locally with a monitor screen
        # cv2.imshow('Object Detection Result', annotated_image)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

if __name__ == '__main__':
    run_object_detection()
