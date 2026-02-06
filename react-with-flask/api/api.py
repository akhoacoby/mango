import time
from flask import Flask, request, jsonify, send_file, make_response
from flask_cors import CORS
from .predict2 import  predict2
from .predict import predict
import numpy as np
import cv2
import os

app = Flask(__name__)
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = 4 * 1024 * 1024

@app.route('/api/time')
def get_current_time():
    return {'time': time.time()}

@app.route('/api/detect', methods=['POST'])
def detect():
    try:
        file = request.files['image']      #for uploaded file
        model = request.form.get('model')   #for text
        image_bytes = file.read()
        npimg = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
        if model == "MyModel":
            predict2(img)
        if model == "YOLOv11":
            predict(img)
        return jsonify({
            'model':model,
            'status': 'success',
            'url': '/api/output.jpg'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/output.jpg')
def serve_output_image():
    #return a Response type object to react
    response = make_response(send_file("output.jpg", mimetype='image/jpeg'))
    #remove cache ? need to diasble cache in network in inspect
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    return response