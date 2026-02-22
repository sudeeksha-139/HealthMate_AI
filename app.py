from flask import Flask, request, jsonify, render_template, redirect, url_for, flash, session,Response

from datetime import timedelta
import pickle
import numpy as np
import pandas as pd
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import cv2
import sys
from cvzone.FaceDetectionModule import FaceDetector
from cvzone.PlotModule import LivePlot
import cvzone
import time
import google.generativeai as genai
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import re

def is_strong_password(password):
    """
    Password rules:
    - At least 8 characters
    - At least one uppercase letter
    - At least one lowercase letter
    - At least one digit
    - At least one special character
    """
    if len(password) < 8:
        return False
    if not re.search(r"[A-Z]", password):
        return False
    if not re.search(r"[a-z]", password):
        return False
    if not re.search(r"[0-9]", password):
        return False
    if not re.search(r"[!@#$%^&*(),.?\":{}|<>]", password):
        return False
    return True





# Video capture settings
realWidth = 640   
realHeight = 480  
videoWidth = 160
videoHeight = 120
videoChannels = 3
videoFrameRate = 15


app = Flask(__name__)



model_name = "microsoft/DialoGPT-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)



# Set up the webcam
webcam = cv2.VideoCapture(0)  # Use the correct camera ID (0 for default, change if needed)
if not webcam.isOpened():
    print("Error: Camera could not be opened.")
    sys.exit()



detector = FaceDetector()

webcam.set(3, realWidth)
webcam.set(4, realHeight)

# Color Magnification Parameters
levels = 3
alpha = 170
minFrequency = 1.0
maxFrequency = 2.0
bufferSize = 150
bufferIndex = 0

plotY = LivePlot(realWidth, realHeight, [60, 120], invert=True)

# Helper methods
def buildGauss(frame, levels):
    pyramid = [frame]
    for level in range(levels):
        frame = cv2.pyrDown(frame)
        pyramid.append(frame)
    return pyramid

def reconstructFrame(pyramid, index, levels):
    filteredFrame = pyramid[index]
    for level in range(levels):
        filteredFrame = cv2.pyrUp(filteredFrame)
    filteredFrame = filteredFrame[:videoHeight, :videoWidth]
    return filteredFrame

fontScale = 1
fontColor = (255,255,255)
lineType = 2
boxColor = (0, 255, 0)
boxWeight = 3

# Initialize Gaussian Pyramid
firstFrame = np.zeros((videoHeight, videoWidth, videoChannels))
firstGauss = buildGauss(firstFrame, levels+1)[levels]
videoGauss = np.zeros((bufferSize, firstGauss.shape[0], firstGauss.shape[1], videoChannels))
fourierTransformAvg = np.zeros((bufferSize))

# Heart rate calculation and other parameters
frequencies = (1.0 * videoFrameRate) * np.arange(bufferSize) / (1.0 * bufferSize)
mask = (frequencies >= minFrequency) & (frequencies <= maxFrequency)

bpmCalculationFrequency = 10
bpmBufferIndex = 0
bpmBufferSize = 10
bpmBuffer = np.zeros((bpmBufferSize))

# Frame generation function
def generate_frames():
    global bufferIndex, bpmBufferIndex, i
    i = 0  # Initialize 'i' at the start of the function
    ptime = 0
    loadingTextLocation = (30, 300)  # Define the position for the "Calculating BPM..." text
    while True:
        success, frame = webcam.read()
        if not success:
            print("Error: Failed to read frame from webcam.")
            break
        else:
            frame, bboxs = detector.findFaces(frame, draw=False)
            frameDraw = frame.copy()
            ftime = time.time()
            fps = 1 / (ftime - ptime)
            ptime = ftime

            cv2.putText(frameDraw, f'FPS: {int(fps)}', (30, 440), 0, 1, [0, 0, 0], thickness=2, lineType=cv2.LINE_AA)
            if bboxs:
                x1, y1, w1, h1 = bboxs[0]['bbox']
                cv2.rectangle(frameDraw, bboxs[0]['bbox'], (255, 0, 255), 2)
                detectionFrame = frame[y1:y1 + h1, x1:x1 + w1]
                detectionFrame = cv2.resize(detectionFrame, (videoWidth, videoHeight))

                # Construct Gaussian Pyramid
                videoGauss[bufferIndex] = buildGauss(detectionFrame, levels + 1)[levels]
                fourierTransform = np.fft.fft(videoGauss, axis=0)

                # Bandpass filter
                fourierTransform[mask == False] = 0

                # Heart rate calculation
                if bufferIndex % bpmCalculationFrequency == 0:
                    i += 1
                    for buf in range(bufferSize):
                        fourierTransformAvg[buf] = np.real(fourierTransform[buf]).mean()
                    hz = frequencies[np.argmax(fourierTransformAvg)]
                    bpm = 60.0 * hz
                    bpmBuffer[bpmBufferIndex] = bpm
                    bpmBufferIndex = (bpmBufferIndex + 1) % bpmBufferSize

                # Amplify and reconstruct the frame
                filtered = np.real(np.fft.ifft(fourierTransform, axis=0))
                filtered = filtered * alpha

                filteredFrame = reconstructFrame(filtered, bufferIndex, levels)
                outputFrame = detectionFrame + filteredFrame
                outputFrame = cv2.convertScaleAbs(outputFrame)

                bufferIndex = (bufferIndex + 1) % bufferSize
                outputFrame_show = cv2.resize(outputFrame, (videoWidth // 2, videoHeight // 2))
                frameDraw[0:videoHeight // 2, (realWidth - videoWidth // 2):realWidth] = outputFrame_show

                bpm_value = bpmBuffer.mean()
                imgPlot = plotY.update(float(bpm_value))

                if i > bpmBufferSize:
                    cvzone.putTextRect(frameDraw, f'BPM: {bpm_value}', (30, 30), scale=2)
                else:
                    cvzone.putTextRect(frameDraw, "Calculating BPM...", loadingTextLocation, scale=2)

            # Convert the processed frame to JPEG for web streaming
            ret, buffer = cv2.imencode('.jpg', frameDraw)
            if not ret:
                print("Error: Failed to encode frame.")
                break
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')







# Setup secret key for session management
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'  # SQLite database file
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

app.secret_key = 'zmdb'


app.permanent_session_lifetime = timedelta(minutes=30)



# User model
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    fullname = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)


    def __repr__(self):
        return f"User('{self.fullname}', '{self.email}', '{self.organization_name}')"
    
    

# Create tables if they don't exist
with app.app_context():
    db.create_all()

# Load the trained SVC model
# Load the new Naive Bayes model
model = pickle.load(open("disease_model.pkl", "rb"))
label_encoder = pickle.load(open("label_encoder.pkl", "rb"))


# Load datasets

symtoms = pd.read_csv('medical_data/symtoms_df.csv')
precautions = pd.read_csv('medical_data/precautions_df.csv')
workout = pd.read_csv('medical_data/workout_df.csv')
description = pd.read_csv('medical_data/description.csv')
medications = pd.read_csv('medical_data/medications.csv')
diets = pd.read_csv('medical_data/diets.csv')


symptoms_dict = {'itching': 0, 'skin_rash': 1, 'nodal_skin_eruptions': 2, 'continuous_sneezing': 3, 'shivering': 4, 'chills': 5, 'joint_pain': 6, 'stomach_pain': 7, 'acidity': 8, 'ulcers_on_tongue': 9, 'muscle_wasting': 10, 'vomiting': 11, 'burning_micturition': 12, 'spotting_ urination': 13, 'fatigue': 14, 'weight_gain': 15, 'anxiety': 16, 'cold_hands_and_feets': 17, 'mood_swings': 18, 'weight_loss': 19, 'restlessness': 20, 'lethargy': 21, 'patches_in_throat': 22, 'irregular_sugar_level': 23, 'cough': 24, 'high_fever': 25, 'sunken_eyes': 26, 'breathlessness': 27, 'sweating': 28, 'dehydration': 29, 'indigestion': 30, 'headache': 31, 'yellowish_skin': 32, 'dark_urine': 33, 'nausea': 34, 'loss_of_appetite': 35, 'pain_behind_the_eyes': 36, 'back_pain': 37, 'constipation': 38, 'abdominal_pain': 39, 'diarrhoea': 40, 'mild_fever': 41, 'yellow_urine': 42, 'yellowing_of_eyes': 43, 'acute_liver_failure': 44, 'fluid_overload': 45, 'swelling_of_stomach': 46, 'swelled_lymph_nodes': 47, 'malaise': 48, 'blurred_and_distorted_vision': 49, 'phlegm': 50, 'throat_irritation': 51, 'redness_of_eyes': 52, 'sinus_pressure': 53, 'runny_nose': 54, 'congestion': 55, 'chest_pain': 56, 'weakness_in_limbs': 57, 'fast_heart_rate': 58, 'pain_during_bowel_movements': 59, 'pain_in_anal_region': 60, 'bloody_stool': 61, 'irritation_in_anus': 62, 'neck_pain': 63, 'dizziness': 64, 'cramps': 65, 'bruising': 66, 'obesity': 67, 'swollen_legs': 68, 'swollen_blood_vessels': 69, 'puffy_face_and_eyes': 70, 'enlarged_thyroid': 71, 'brittle_nails': 72, 'swollen_extremeties': 73, 'excessive_hunger': 74, 'extra_marital_contacts': 75, 'drying_and_tingling_lips': 76, 'slurred_speech': 77, 'knee_pain': 78, 'hip_joint_pain': 79, 'muscle_weakness': 80, 'stiff_neck': 81, 'swelling_joints': 82, 'movement_stiffness': 83, 'spinning_movements': 84, 'loss_of_balance': 85, 'unsteadiness': 86, 'weakness_of_one_body_side': 87, 'loss_of_smell': 88, 'bladder_discomfort': 89, 'foul_smell_of urine': 90, 'continuous_feel_of_urine': 91, 'passage_of_gases': 92, 'internal_itching': 93, 'toxic_look_(typhos)': 94, 'depression': 95, 'irritability': 96, 'muscle_pain': 97, 'altered_sensorium': 98, 'red_spots_over_body': 99, 'belly_pain': 100, 'abnormal_menstruation': 101, 'dischromic _patches': 102, 'watering_from_eyes': 103, 'increased_appetite': 104, 'polyuria': 105, 'family_history': 106, 'mucoid_sputum': 107, 'rusty_sputum': 108, 'lack_of_concentration': 109, 'visual_disturbances': 110, 'receiving_blood_transfusion': 111, 'receiving_unsterile_injections': 112, 'coma': 113, 'stomach_bleeding': 114, 'distention_of_abdomen': 115, 'history_of_alcohol_consumption': 116, 'fluid_overload.1': 117, 'blood_in_sputum': 118, 'prominent_veins_on_calf': 119, 'palpitations': 120, 'painful_walking': 121, 'pus_filled_pimples': 122, 'blackheads': 123, 'scurring': 124, 'skin_peeling': 125, 'silver_like_dusting': 126, 'small_dents_in_nails': 127, 'inflammatory_nails': 128, 'blister': 129, 'red_sore_around_nose': 130, 'yellow_crust_ooze': 131}
diseases_list = {15: 'Fungal infection', 4: 'Allergy', 16: 'GERD', 9: 'Chronic cholestasis', 14: 'Drug Reaction', 33: 'Peptic ulcer diseae', 1: 'AIDS', 12: 'Diabetes ', 17: 'Gastroenteritis', 6: 'Bronchial Asthma', 23: 'Hypertension ', 30: 'Migraine', 7: 'Cervical spondylosis', 32: 'Paralysis (brain hemorrhage)', 28: 'Jaundice', 29: 'Malaria', 8: 'Chicken pox', 11: 'Dengue', 37: 'Typhoid', 40: 'hepatitis A', 19: 'Hepatitis B', 20: 'Hepatitis C', 21: 'Hepatitis D', 22: 'Hepatitis E', 3: 'Alcoholic hepatitis', 36: 'Tuberculosis', 10: 'Common Cold', 34: 'Pneumonia', 13: 'Dimorphic hemmorhoids(piles)', 18: 'Heart attack', 39: 'Varicose veins', 26: 'Hypothyroidism', 24: 'Hyperthyroidism', 25: 'Hypoglycemia', 31: 'Osteoarthristis', 5: 'Arthritis', 0: '(vertigo) Paroymsal  Positional Vertigo', 2: 'Acne', 38: 'Urinary tract infection', 35: 'Psoriasis', 27: 'Impetigo'}




# Disease database
disease_info = {
    "fungal infection": {
        "info": "Fungal infections can affect various parts of the body...",
        "symptoms": ["Skin rash", "Itching", "Nail changes", "Localized pain"],
        "see_doctor": ["Severe rash", "Spreading infection", "Fever", "Difficulty breathing"]
    },
    "allergy": {
        "info": "An allergy is a reaction by your immune system...",
        "symptoms": ["Sneezing", "Runny nose", "Itching", "Rashes", "Swelling"],
        "see_doctor": ["Difficulty breathing", "Swelling of the face or throat", "Dizziness", "Loss of consciousness"]
    },
    "gerd": {
        "info": "GERD (Gastroesophageal Reflux Disease) is a digestive disorder...",
        "symptoms": ["Heartburn", "Regurgitation", "Difficulty swallowing", "Chest pain"],
        "see_doctor": ["Severe chest pain", "Difficulty swallowing that worsens", "Weight loss", "Vomiting blood"]
    },
    "chronic cholestasis": {
        "info": "Chronic cholestasis is a condition where the flow of bile from the liver is reduced...",
        "symptoms": ["Jaundice", "Itching", "Dark urine", "Pale stools"],
        "see_doctor": ["Worsening jaundice", "Severe abdominal pain", "Confusion"]
    },
    "drug reaction": {
        "info": "A drug reaction is an adverse effect to a medication...",
        "symptoms": ["Rash", "Itching", "Hives", "Swelling"],
        "see_doctor": ["Difficulty breathing", "Swelling of the face or throat", "Severe blistering or peeling skin"]
    },
    "peptic ulcer diseae": {
        "info": "Peptic ulcer disease involves sores that develop on the lining of the stomach...",
        "symptoms": ["Stomach pain", "Bloating", "Nausea", "Vomiting"],
        "see_doctor": ["Severe abdominal pain", "Vomiting blood", "Black, tarry stools"]
    },
    "aids": {
        "info": "AIDS (Acquired Immunodeficiency Syndrome) is a chronic, potentially life-threatening condition...",
        "symptoms": ["Fatigue", "Fever", "Swollen lymph nodes", "Weight loss", "Opportunistic infections"],
        "see_doctor": ["Seek immediate medical care if you suspect HIV infection..."]
    },
    "diabetes ": {
        "info": "Diabetes is a chronic metabolic disease characterized by elevated levels of blood glucose...",
        "symptoms": ["Increased thirst", "Frequent urination", "Increased hunger", "Unexplained weight loss", "Fatigue"],
        "see_doctor": ["Severe symptoms of high or low blood sugar", "Signs of complications..."]
    },
    "gastroenteritis": {
        "info": "Gastroenteritis, often called 'stomach flu,' is an inflammation of the stomach and intestines...",
        "symptoms": ["Diarrhea", "Vomiting", "Stomach cramps", "Fever"],
        "see_doctor": ["Severe dehydration", "Bloody stool", "High fever", "Symptoms lasting more than a few days"]
    },
    "bronchial asthma": {
        "info": "Bronchial asthma is a chronic respiratory disease characterized by inflammation and narrowing of the airways...",
        "symptoms": ["Wheezing", "Coughing", "Shortness of breath", "Chest tightness"],
        "see_doctor": ["Severe shortness of breath", "Blue lips or face", "Inability to speak in full sentences"]
    },
    "hypertension ": {
        "info": "Hypertension, or high blood pressure, is a condition in which the force of the blood against the artery walls is too high...",
        "symptoms": ["Often no symptoms", "Severe headache", "Chest pain", "Shortness of breath (in severe cases)"],
        "see_doctor": ["Sudden severe headache", "Chest pain", "Severe shortness of breath"]
    },
    "migraine": {
        "info": "A migraine is a type of headache that can cause severe throbbing pain...",
        "symptoms": ["Severe headache (often one-sided)", "Nausea", "Vomiting", "Sensitivity to light and sound"],
        "see_doctor": ["Sudden, severe headache", "Headache with fever, stiff neck, vision changes, or weakness"]
    },
    "cervical spondylosis": {
        "info": "Cervical spondylosis is a common age-related condition that affects the discs and joints in the neck...",
        "symptoms": ["Neck pain", "Stiffness", "Headache", "Pain radiating to the shoulder or arms", "Numbness or weakness in arms or hands"],
        "see_doctor": ["Sudden onset of severe pain", "Progressive weakness or numbness", "Loss of bowel or bladder control"]
    },
    "paralysis (brain hemorrhage)": {
        "info": "Paralysis due to brain hemorrhage (stroke) is a serious condition involving loss of muscle function...",
        "symptoms": ["Sudden weakness or numbness of the face, arm, or leg", "Sudden trouble speaking or understanding", "Sudden trouble seeing", "Sudden dizziness or loss of balance", "Sudden severe headache"],
        "see_doctor": ["**This is a medical emergency. Seek immediate medical attention.**"]
    },
    "jaundice": {
        "info": "Jaundice is a condition characterized by yellowing of the skin, whites of the eyes, and mucous membranes...",
        "symptoms": ["Yellowing of the skin and eyes", "Dark urine", "Pale stools", "Itching"],
        "see_doctor": ["Worsening jaundice", "Abdominal pain", "Fever"]
    },
    "malaria": {
        "info": "Malaria is a mosquito-borne infectious disease caused by parasitic protozoans...",
        "symptoms": ["Fever", "Chills", "Sweating", "Headache", "Muscle pain", "Fatigue"],
        "see_doctor": ["High fever", "Confusion", "Seizures", "If you have traveled to a malaria-prone area..."]
    },
    "chicken pox": {
        "info": "Chickenpox is a highly contagious viral infection caused by the varicella-zoster virus...",
        "symptoms": ["Itchy, blister-like rash", "Fever", "Fatigue", "Headache"],
        "see_doctor": ["Rash spreads to the eyes", "High fever", "Signs of skin infection", "If you are an adult"]
    },
    "dengue": {
        "info": "Dengue fever is a mosquito-borne viral infection that can cause a high fever...",
        "symptoms": ["High fever", "Severe headache", "Pain behind the eyes", "Muscle and joint pain", "Rash"],
        "see_doctor": ["Severe abdominal pain", "Persistent vomiting", "Bleeding gums or nose", "Fatigue or restlessness"]
    },
    "typhoid": {
        "info": "Typhoid fever is a bacterial infection caused by Salmonella Typhi...",
        "symptoms": ["High fever", "Headache", "Abdominal pain", "Constipation or diarrhea", "Rash"],
        "see_doctor": ["High fever that doesn't improve", "Severe abdominal pain", "Bloody stool"]
    },
    "hepatitis a": {
        "info": "Hepatitis A is a highly contagious liver infection caused by the hepatitis A virus...",
        "symptoms": ["Fatigue", "Jaundice", "Abdominal pain", "Nausea", "Fever", "Dark urine", "Pale stools"],
        "see_doctor": ["Worsening jaundice", "Severe abdominal pain", "Signs of liver failure"]
    },
    "hepatitis b": {
        "info": "Hepatitis B is a serious liver infection caused by the hepatitis B virus...",
        "symptoms": ["Fatigue", "Jaundice", "Abdominal pain", "Nausea", "Vomiting"],
        "see_doctor": ["Worsening jaundice", "Severe abdominal pain", "Signs of liver failure"]
    },
    "hepatitis c": {
        "info": "Hepatitis C is a liver infection caused by the hepatitis C virus...",
        "symptoms": ["Often no symptoms initially", "Fatigue", "Jaundice (later stages)"],
        "see_doctor": ["If you suspect exposure or develop symptoms of liver disease"]
    },
    "hepatitis d": {
        "info": "Hepatitis D is a liver infection caused by the hepatitis D virus...",
        "symptoms": ["Similar to hepatitis B, often more severe"],
        "see_doctor": ["Worsening symptoms of hepatitis B"]
    },
    "hepatitis e": {
        "info": "Hepatitis E is a liver infection caused by the hepatitis E virus...",
        "symptoms": ["Fatigue", "Jaundice", "Abdominal pain", "Nausea", "Vomiting"],
        "see_doctor": ["Worsening jaundice", "Severe abdominal pain", "If you are pregnant"]
    },
    "alcoholic hepatitis": {
        "info": "Alcoholic hepatitis is inflammation of the liver caused by heavy alcohol use...",
        "symptoms": ["Jaundice", "Abdominal pain", "Nausea", "Fever", "Fatigue"],
        "see_doctor": ["Seek immediate medical attention if you develop these symptoms..."]
    },
    "tuberculosis": {
        "info": "Tuberculosis (TB) is an infectious disease usually caused by the bacterium Mycobacterium tuberculosis...",
        "symptoms": ["Persistent cough", "Coughing up blood", "Chest pain", "Night sweats", "Weight loss", "Fatigue", "Fever"],
        "see_doctor": ["Persistent cough, especially with other symptoms like fever, night sweats, or weight loss"]
    },
    "common cold": {
        "info": "The common cold is a viral infection of the upper respiratory tract...",
        "symptoms": ["Runny nose", "Sore throat", "Cough", "Sneezing", "Congestion"],
        "see_doctor": ["High fever", "Difficulty breathing", "Chest pain", "Symptoms worsen or don't improve after a week"]
    },
    "pneumonia": {
        "info": "Pneumonia is an infection of the lungs that can be caused by bacteria, viruses, or fungi...",
        "symptoms": ["Cough", "Fever", "Chills", "Shortness of breath", "Chest pain"],
        "see_doctor": ["Difficulty breathing", "Chest pain", "High fever", "Blue lips or fingertips"]
    },
    "dimorphic hemmorhoids(piles)": {
        "info": "Hemorrhoids (piles) are swollen veins in the anus and lower rectum...",
        "symptoms": ["Pain or discomfort around the anus", "Bleeding during bowel movements", "Itching or irritation", "Swelling around the anus"],
        "see_doctor": ["Severe pain", "Significant bleeding", "Prolapsed hemorrhoids that cannot be pushed back in"]
    },
    "heart attack": {
        "info": "A heart attack occurs when the flow of blood to the heart is blocked...",
        "symptoms": ["Chest pain or discomfort", "Pain radiating to the arm, jaw, neck, or back", "Shortness of breath", "Nausea", "Sweating", "Dizziness"],
        "see_doctor": ["**This is a medical emergency. Seek immediate medical attention.**"]
    },
    "varicose veins": {
        "info": "Varicose veins are enlarged, twisted veins, usually in the legs...",
        "symptoms": ["Visible bulging veins", "Aching or heavy feeling in the legs", "Swelling in the legs and ankles", "Pain after sitting or standing for a long time"],
        "see_doctor": ["Painful or swollen legs", "Skin changes or ulcers near varicose veins", "Bleeding from varicose veins"]
    },
    "hypothyroidism": {
        "info": "Hypothyroidism is a condition in which the thyroid gland doesn't produce enough thyroid hormone...",
        "symptoms": ["Fatigue", "Weight gain", "Cold intolerance", "Dry skin", "Constipation", "Depression"],
        "see_doctor": ["Severe fatigue", "Significant weight gain or loss", "Changes in heart rate"]
    },
    "hyperthyroidism": {
        "info": "Hyperthyroidism is a condition in which the thyroid gland produces too much thyroid hormone...",
        "symptoms": ["Weight loss", "Rapid heartbeat", "Anxiety", "Sweating", "Heat intolerance", "Tremors"],
        "see_doctor": ["Rapid or irregular heartbeat", "Sudden weight loss", "Severe anxiety or agitation"]
    },
    "hypoglycemia": {
        "info": "Hypoglycemia is low blood sugar...",
        "symptoms": ["Shakiness", "Sweating", "Dizziness", "Confusion", "Rapid heartbeat", "Anxiety"],
        "see_doctor": ["Severe confusion or loss of consciousness", "Frequent episodes of hypoglycemia"]
    },
    "osteoarthristis": {
        "info": "Osteoarthritis is a degenerative joint disease that results from breakdown of joint cartilage...",
        "symptoms": ["Joint pain", "Stiffness", "Swelling", "Decreased range of motion"],
        "see_doctor": ["Severe joint pain that interferes with daily activities", "Sudden swelling or redness of a joint"]
    },
    "arthritis": {
        "info": "Arthritis is a general term for conditions that involve inflammation of the joints...",
        "symptoms": ["Joint pain", "Stiffness", "Swelling", "Redness", "Decreased range of motion"],
        "see_doctor": ["Severe joint pain and swelling", "Inability to move a joint", "Symptoms affecting multiple joints"]
    },
    "(vertigo) paroymsal  positional vertigo": {
        "info": "Benign Paroxysmal Positional Vertigo (BPPV) is a common cause of vertigo...",
        "symptoms": ["Brief episodes of dizziness or spinning sensation triggered by head movements"],
        "see_doctor": ["Vertigo that lasts for a long time", "Vertigo accompanied by hearing loss, headache, or neurological symptoms"]
    },
    "acne": {
        "info": "Acne is a common skin condition that occurs when hair follicles become clogged with oil...",
        "symptoms": ["Pimples", "Blackheads", "Whiteheads", "Cysts"],
        "see_doctor": ["Severe acne that doesn't improve with over-the-counter treatments", "Painful or inflamed cysts"]
    },
    "urinary tract infection": {
        "info": "A urinary tract infection (UTI) is an infection of the urinary system...",
        "symptoms": ["Pain or burning during urination", "Frequent urination", "Urgent need to urinate", "Cloudy or strong-smelling urine", "Pain in the lower abdomen or back"],
        "see_doctor": ["Fever", "Back pain", "Blood in urine"]
    },
    "psoriasis": {
        "info": "Psoriasis is a chronic autoimmune disease that causes raised, red, scaly patches on the skin...",
        "symptoms": ["Raised, red patches of skin covered with silvery scales", "Thickened, pitted, or ridged nails", "Joint pain and stiffness"],
        "see_doctor": ["Severe or widespread rash", "Joint pain", "If over-the-counter treatments are not effective"]
    },
    "impetigo": {
        "info": "Impetigo is a highly contagious bacterial skin infection that commonly affects infants and young children...",
        "symptoms": ["Red sores that quickly rupture, ooze, and form a honey-colored crust", "Itching"],
        "see_doctor": ["Widespread infection", "Fever"]
    }
}


def predict_disease(symptom_list):
    """Predict the disease using the new Naive Bayes model."""
    input_vector = np.zeros(len(symptoms_dict))

    # Create input vector
    for symptom in symptom_list:
        if symptom in symptoms_dict:
            input_vector[symptoms_dict[symptom]] = 1

    input_vector = input_vector.reshape(1, -1)

    # NEW MODEL
    prediction = model.predict(input_vector)[0]

    # DECODE USING LABEL ENCODER
    predicted_disease = label_encoder.inverse_transform([prediction])[0]

    return predicted_disease



def get_details(disease):
    """Retrieve disease details such as description, precautions, medication, workout, and diet."""
    details = {
        "description": description.loc[description['Disease'] == disease, 'Description'].values[0] if disease in description['Disease'].values else "No description available",
        "precautions": precautions.loc[precautions['Disease'] == disease].values.tolist()[0][1:] if disease in precautions['Disease'].values else [],
        "workout": workout.loc[workout['disease'] == disease, 'workout'].values[0] if disease in workout['disease'].values else "No workout recommendation",
        "medication": medications.loc[medications['Disease'] == disease, 'Medication'].values[0] if disease in medications['Disease'].values else "No medication recommendation",
        "diet": diets.loc[diets['Disease'] == disease, 'Diet'].values[0] if disease in diets['Disease'].values else "No diet recommendation"
        
    }
        # Extract symptoms
    predicted_symptoms_info = symtoms[symtoms['Disease'] == disease][['Symptom_1', 'Symptom_2', 'Symptom_3', 'Symptom_4']].values
    predicted_symptoms_info = pd.unique(predicted_symptoms_info.ravel())  # Flatten and get unique symptoms
    predicted_symptoms_info = pd.Series(predicted_symptoms_info).dropna().tolist()  # Drop NaN values
    
    # Add symptoms to details
    details["symptoms"] = predicted_symptoms_info if predicted_symptoms_info else ["No symptom data available"]
    return details


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/chat', methods=['GET', 'POST'])
def chat():
    if 'user_id' not in session:
        return redirect('/login')
    if 'chat_history' not in session:
        session['chat_history'] = []
    if 'step' not in session:
        session['step'] = 'disease'

    chat_history = session['chat_history']
    step = session['step']

    if request.method == 'POST':
        user_input = request.form['user_input'].strip().lower()
        chat_history.append(("You", user_input))

        if step == 'disease':
            if user_input in disease_info:
                session['selected_disease'] = user_input
                session['step'] = 'option'
                chat_history.append(("Bot", f"You selected **{user_input.title()}**.\nChoose an option: **info**, **symptoms**, **doctor to care**"))
            else:
                chat_history.append(("Bot", "❌ Invalid disease. Please choose from: " + ", ".join([f"`{d}`" for d in disease_info.keys()])))
        elif step == 'option':
            disease = session.get('selected_disease')
            if disease:
                if user_input == 'info':
                    chat_history.append(("Bot", f"ℹ️ Info: {disease_info[disease]['info']}"))
                elif user_input == 'symptoms':
                    symptoms = '\n- '.join(disease_info[disease]['symptoms'])
                    chat_history.append(("Bot", f"🤒 Symptoms of {disease.title()}:\n- {symptoms}"))
                elif user_input == 'doctor to care':
                    care = '\n- '.join(disease_info[disease]['see_doctor'])
                    chat_history.append(("Bot", f"🩺 When to see a doctor:\n- {care}"))
                else:
                    chat_history.append(("Bot", "❗Invalid option. Please choose: info / symptoms / doctor to care"))
                    session['chat_history'] = chat_history
                    return redirect(url_for('chat'))

                # Loop again
                session['step'] = 'disease'
                chat_history.append(("Bot", "🔁 You can now type another disease to continue."))
            else:
                chat_history.append(("Bot", "⚠️ Unexpected error. Please restart."))

        session['chat_history'] = chat_history
        return redirect(url_for('chat'))

    return render_template('chat.html', chat_history=chat_history, disease_list=disease_info.keys())

@app.route('/reset')
def reset():
    session.pop('chat_history', None)  # Safely remove the key if it exists
    return redirect(url_for('chat'))




@app.route('/bmi')
def index():
    if 'user_id' not in session:
        return redirect('/login')
    return render_template('bmi.html')

# Flask route to stream the video feed
@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')



@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        message = request.form['message']

        print(f"New Contact Form Submission: {name}, {email}, {message}")
        flash('Thank you for contacting us!', 'success')


        return redirect(url_for('home'))  # redirect to home

    return render_template('contact.html', name="", email="", message="")

@app.route('/about')
def about():
    return render_template('about.html')



@app.route('/test')
def test():
    return render_template('test.html')





@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        fullname = request.form['fullname']
        email = request.form['email']
        password = request.form['password']

        # STEP 2: STRONG PASSWORD VALIDATION
        if not is_strong_password(password):
            flash(
                'Password must be at least 8 characters long and include '
                'uppercase, lowercase, number, and special character.',
                'danger'
            )
            return redirect(url_for('register'))

        # Check if user already exists
        existing_user = User.query.filter_by(email=email).first()
        if existing_user:
            flash('Email address already exists', 'danger')
            return redirect(url_for('register'))

        # Hash the password before storing
        hashed_password = generate_password_hash(password, method='pbkdf2:sha256')

        # Create new user
        new_user = User(
            fullname=fullname,
            email=email,
            password=hashed_password
        )
        db.session.add(new_user)
        db.session.commit()

        flash('Registration successful, you can now login!', 'success')
        return redirect(url_for('login'))

    return render_template('login.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        # Find user by email
        user = User.query.filter_by(email=email).first()

        if user and check_password_hash(user.password, password):
            session['user_id'] = user.id  # Store user ID in session
            session['email'] = user.email
            flash('Login successful', 'success')
            return redirect(url_for('home'))
        else:
            flash('Login unsuccessful. Check email and/or password', 'danger')

    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()  # Clear session data
    flash('You have been logged out', 'info')
    return redirect(url_for('login'))






import numpy as np

@app.route('/predict', methods=['POST', 'GET'])
def predict():
    if 'user_id' not in session:
        return redirect('/login')
    if request.method == 'GET':
        return render_template('predict.html')
    
    data = request.get_json()
    symptoms = data.get('symptoms', [])
    
    if not symptoms:
        return jsonify({"error": "No symptoms provided"}), 400
    
    disease = predict_disease(symptoms)
    details = get_details(disease)
    
    print(disease)
    print(details)
    
    # Clean the details dictionary
    cleaned_details = {}
    for key, value in details.items():
        if isinstance(value, list):
            # Remove NaN values and any empty strings from the list
            cleaned_value = [item for item in value if item not in [None, '', np.nan]]
            cleaned_details[key] = cleaned_value if cleaned_value else ['No data available']
        elif value not in [None, '', np.nan]:
            cleaned_details[key] = value
    
    return jsonify({"disease": disease, "details": cleaned_details})



if __name__ == '__main__':
    app.run(debug=True)
