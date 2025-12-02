import streamlit as st
import cv2
import numpy as np
import easyocr
from ultralytics import YOLO
from PIL import Image
from datetime import datetime
import string

# Select Device
input_device = 0

# Initialize the easyocr reader
reader = easyocr.Reader(['en'], gpu=True)

license_plate_detector_model = YOLO('models/license_plate_detector.pt')

# Mapping dictionaries for character conversion
dict_char_to_int = {'O': '0', 'I': '1', 'J': '3', 'A': '4', 'G': '6', 'S': '5'}
dict_int_to_char = {'0': 'O', '1': 'I', '3': 'J', '4': 'A', '6': 'G', '5': 'S'}

def license_complies_format(text):
    if len(text) != 7:
        return False

    if (text[0] in string.ascii_uppercase or text[0] in dict_int_to_char.keys()) and \
       (text[1] in string.ascii_uppercase or text[1] in dict_int_to_char.keys()) and \
       (text[2] in string.digits or text[2] in dict_char_to_int.keys()) and \
       (text[3] in string.digits or text[3] in dict_char_to_int.keys()) and \
       (text[4] in string.ascii_uppercase or text[4] in dict_int_to_char.keys()) and \
       (text[5] in string.ascii_uppercase or text[5] in dict_int_to_char.keys()) and \
       (text[6] in string.ascii_uppercase or text[6] in dict_int_to_char.keys()):
        return True
    return False

def format_license(text):
    license_plate_ = ''
    mapping = {0: dict_int_to_char, 1: dict_int_to_char, 4: dict_int_to_char, 5: dict_int_to_char, 6: dict_int_to_char,
               2: dict_char_to_int, 3: dict_char_to_int}
    for j in [0, 1, 2, 3, 4, 5, 6]:
        if text[j] in mapping[j].keys():
            license_plate_ += mapping[j][text[j]]
        else:
            license_plate_ += text[j]
    return license_plate_

def read_license_plate(license_plate_crop):
    detections = reader.readtext(license_plate_crop)

    for detection in detections:
        bbox, text, score = detection

        text = text.upper().replace(' ', '')

        if license_complies_format(text):
            return format_license(text), score

    return None, None

def crop_license_plates(license_plates, image):
    cropped_license_plates, coordinates = [], []

    for license_plate in license_plates:
        temp = license_plate.boxes.data.tolist()
        if not temp:
            return None, None 

        for car in temp:
            x1, y1, x2, y2, score, class_id = car
            license_plate_crop = np.array(image)[int(y1):int(y2), int(x1): int(x2), :]
            cropped_license_plates.append(license_plate_crop)
            coordinates.append([x1, y1, x2, y2])

    return cropped_license_plates, coordinates

def process_frame(frame):
    # Detect license plates in the frame
    results = license_plate_detector_model(frame)
    
    # Crop the detected license plates
    cropped_license_plates, coordinates = crop_license_plates(results, frame)
    if not cropped_license_plates:
        return frame, []
    
    # Perform OCR on the cropped license plates
    texts = []
    for plate_img in cropped_license_plates:
        text, _ = read_license_plate(plate_img)
        if text:
            texts.append(text)
    
    # Draw bounding boxes around the detected license plates and show OCR results
    for (x1, y1, x2, y2), text in zip(coordinates, texts):
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(frame, text, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    return frame, texts

def main():
    st.title("Real-Time License Plate Detection and OCR")
    st.write("This app detects license plates in a live video feed from a file and displays the recognized license plate numbers with timestamps.")

    # Placeholder for video feed
    video_placeholder = st.empty()
    
    # Placeholder for license plate table
    license_plate_table = st.empty()
    
    # Initialize video capture from file
    cap = cv2.VideoCapture(input_device)

    # List to store unique license plate numbers with timestamps
    unique_license_plates = []

    stop_button = st.button('Stop', key='stop_button')

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame, texts = process_frame(frame)

        # Add detected license plates to the list with timestamps
        for text in texts:
            if text not in [item['License Plate'] for item in unique_license_plates]:
                unique_license_plates.append({"Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "License Plate": text})

        # Display the frame
        video_placeholder.image(frame, channels="BGR")
        
        # Display the unique license plates with timestamps in a table
        license_plate_table.table(unique_license_plates)
        
        if stop_button:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
