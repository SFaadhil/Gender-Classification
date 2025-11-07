import cv2
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model

CLASSES = ['Male','Female','Other']

def run_inference(yolo_weights_path, gender_model_path, camera_index=0):
    face_detector = YOLO(yolo_weights_path)
    gender_model = load_model(gender_model_path)
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError('Cannot open camera')

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_detector.predict(rgb, verbose=False)
            faces = []
            try:
                boxes = results[0].boxes
                if boxes is not None:
                    faces = boxes.xyxy.cpu().numpy()
            except Exception:
                faces = []

            male_count, female_count, other_count = 0,0,0
            for box in faces:
                x1,y1,x2,y2 = map(int, box[:4])
                x1, y1 = max(0,x1), max(0,y1)
                x2, y2 = min(frame.shape[1]-1, x2), min(frame.shape[0]-1, y2)
                if x2<=x1 or y2<=y1:
                    continue
                roi = frame[y1:y2, x1:x2]
                try:
                    face = cv2.resize(roi, (64,64)).astype('float32')/255.0
                except Exception:
                    continue
                face_input = np.expand_dims(face, axis=0)
                pred = gender_model.predict(face_input, verbose=0)
                idx = int(np.argmax(pred, axis=1)[0])
                label = CLASSES[idx] if idx < len(CLASSES) else 'Unknown'
                if label=='Male':
                    male_count +=1
                    color=(255,0,0)
                elif label=='Female':
                    female_count +=1
                    color=(0,0,255)
                else:
                    other_count +=1
                    color=(0,255,255)
                cv2.rectangle(frame, (x1,y1),(x2,y2), color, 2)
                cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, f"Male: {male_count} | Female: {female_count} | Other: {other_count}", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0),2)
            cv2.imshow('Gender Inference', frame)
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
