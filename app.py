import os
from flask import Flask, request, render_template
from ultralytics import YOLO
import time
import cv2

app = Flask(__name__)

# load model yolov11
model = YOLO('model/best.pt')

UPLOAD_FOLDER = 'static/uploads'
RESULT_FOLDER = 'static/outputs'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER

# route untuk menerima gambar
@app.route('/', methods=['GET','POST'])
def index():
    if request.method == 'POST':

        file = request.files['file']
        filename = f"upload_{int(time.time())}.jpg"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        results = model(file_path)

        # height, width = results[0].orig_shape
        # scale_factor = max(height, width) / 800
        # lw = max(1, int(2 * scale_factor))         
        # fs = 0.4 if lw == 1 else 0.5              

        annotated_img = results[0].plot(         
            # line_width=lw,
            # font_size=fs
        )

        result_image_path = os.path.join(RESULT_FOLDER, f"result_{filename}")
        cv2.imwrite(result_image_path, annotated_img)

        return render_template('detection.html', 
                               original_image = filename, 
                               result_image=f"outputs/result_{filename}")

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug = True)
