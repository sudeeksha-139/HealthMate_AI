from flask import Flask, render_template, request, session, redirect, url_for
from datetime import timedelta

app = Flask(__name__)
app.secret_key = 'your_secret_key'
app.permanent_session_lifetime = timedelta(minutes=30)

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

@app.route('/', methods=['GET', 'POST'])
def index():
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
                    return redirect(url_for('index'))

                # Loop again
                session['step'] = 'disease'
                chat_history.append(("Bot", "🔁 You can now type another disease to continue."))
            else:
                chat_history.append(("Bot", "⚠️ Unexpected error. Please restart."))

        session['chat_history'] = chat_history
        return redirect(url_for('index'))

    return render_template('test.html', chat_history=chat_history, disease_list=disease_info.keys())

@app.route('/reset')
def reset():
    session.clear()
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)
