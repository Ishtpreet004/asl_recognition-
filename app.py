from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
import onnxruntime as ort
import json

app = Flask(__name__)

# Load ONNX model
session = ort.InferenceSession('model/asl_model.onnx')
input_name = session.get_inputs()[0].name
print("Model loaded successfully!")

# Load class indices
with open('model/class_indices.json', 'r') as f:
    class_indices = json.load(f)
classes = {v: k for k, v in class_indices.items()}

camera = cv2.VideoCapture(0)
current_prediction = {'sign': '', 'confidence': 0}

def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # Fixed centered box
        box_size = 300
        x_min = w//2 - box_size//2
        y_min = h//2 - box_size//2
        x_max = w//2 + box_size//2
        y_max = h//2 + box_size//2

        # Draw outer glow effect
        cv2.rectangle(frame,
                     (x_min - 3, y_min - 3),
                     (x_max + 3, y_max + 3),
                     (0, 150, 0), 1)

        # Draw main box
        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max),
                     (0, 255, 0), 2)

        # Draw corner markers
        corner_len = 20
        corner_color = (0, 255, 255)
        corner_thickness = 3

        # Top left
        cv2.line(frame, (x_min, y_min),
                (x_min + corner_len, y_min), corner_color, corner_thickness)
        cv2.line(frame, (x_min, y_min),
                (x_min, y_min + corner_len), corner_color, corner_thickness)

        # Top right
        cv2.line(frame, (x_max, y_min),
                (x_max - corner_len, y_min), corner_color, corner_thickness)
        cv2.line(frame, (x_max, y_min),
                (x_max, y_min + corner_len), corner_color, corner_thickness)

        # Bottom left
        cv2.line(frame, (x_min, y_max),
                (x_min + corner_len, y_max), corner_color, corner_thickness)
        cv2.line(frame, (x_min, y_max),
                (x_min, y_max - corner_len), corner_color, corner_thickness)

        # Bottom right
        cv2.line(frame, (x_max, y_max),
                (x_max - corner_len, y_max), corner_color, corner_thickness)
        cv2.line(frame, (x_max, y_max),
                (x_max, y_max - corner_len), corner_color, corner_thickness)

        # Label above box
        cv2.putText(frame, "Place hand here",
                   (x_min, y_min - 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                   (0, 255, 0), 2)

        # Preprocess ROI
        roi = frame[y_min:y_max, x_min:x_max]
        img = cv2.resize(roi, (64, 64))
        img = img / 255.0
        img = img.astype(np.float32)
        img = np.expand_dims(img, axis=0)

        # Predict
        prediction = session.run(None, {input_name: img})[0]
        predicted_index = np.argmax(prediction)
        predicted_class = classes[predicted_index]
        confidence = np.max(prediction) * 100

        current_prediction['sign'] = predicted_class
        current_prediction['confidence'] = round(float(confidence), 1)

        # Background rectangle for text
        cv2.rectangle(frame, (0, 0), (350, 100),
                     (0, 0, 0), -1)

        # Display prediction
        cv2.putText(frame, f"Sign: {predicted_class}",
                   (10, 45),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                   (0, 255, 0), 3)
        cv2.putText(frame, f"Confidence: {confidence:.1f}%",
                   (10, 85),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                   (255, 255, 0), 2)

        # Tips text at bottom
        cv2.putText(frame, "Use plain background for better accuracy",
                   (10, h - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                   (200, 200, 200), 1)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' +
               frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(
        generate_frames(), 
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route('/get_prediction')
def get_prediction():
    return jsonify(current_prediction)

if __name__ == '__main__':
    app.run(debug=True)