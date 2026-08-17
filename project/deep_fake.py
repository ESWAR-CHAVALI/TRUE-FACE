#%%
import os
import numpy as np
import cv2
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from mtcnn import MTCNN

# Load the trained deepfake detection model
model = load_model('cnn_model.h5')

# Initialize MTCNN face detector
detector = MTCNN()

def detect_and_crop_face(frame):
    """
    Detects and crops the face from a video frame using MTCNN.
    Returns the cropped face or None if no face is found.
    """
    results = detector.detect_faces(frame)
    
    if results:
        x, y, width, height = results[0]['box']
        face = frame[y:y+height, x:x+width]
        face = cv2.resize(face, (128, 128))  # Resize to model input size
        return face
    return None  # No face detected

def preprocess_face(face):
    """Preprocess the face before feeding it into the CNN model."""
    img_array = image.img_to_array(face)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0  # Normalize to [0, 1]
    return img_array

def predict_video(video_path, frame_skip=5, max_frames=100):
    """
    Predicts whether a video is real or deepfake.
    
    - frame_skip: Process every nth frame to improve efficiency.
    - max_frames: Limit the number of frames analyzed.
    
    Returns the overall decision based on frame predictions.
    """
    cap = cv2.VideoCapture(video_path)
    frame_count, fake_count, real_count = 0, 0, 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame_count >= max_frames:  # Stop if video ends or max frames reached
            break
        
        if frame_count % frame_skip == 0:  # Process every nth frame
            face = detect_and_crop_face(frame)
            
            if face is not None:
                processed_face = preprocess_face(face)
                prediction = model.predict(processed_face)[0][0]
                print(prediction)
                
                if prediction > 0.4:
                    fake_count += 1
                else:
                    real_count += 1

        frame_count += 1
    print(fake_count, real_count)
    cap.release()
    cv2.destroyAllWindows()

    # Final decision based on majority vote
    if fake_count > real_count:
        return "Deepfake Detected 🚨"
    else:
        return "Real Video ✅"

# Example Usage:
video_path = "deep Fake.mp4"  # Provide the video file path
result = predict_video(video_path)
print(result)
