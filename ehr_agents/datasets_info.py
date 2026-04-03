medical_name = {
    "NBPd": "Diastolic blood pressure", 
    'FiO2': "Fraction inspired oxygen", 
    "Glucose": "Blood glucose",
    'HR': "Heart Rate", 
    'NBPm': "Mean blood pressure", 
    'SpO2': "Oxygen saturation", 
    'RR': "Respiratory rate", 
    'NBPs': "Systolic blood pressure", 
    'Temp_F': "Temperature",
    'PH': "pH",

    'creatinine_serum_plasma': "Serum/Plasma Creatinine",
    'urea_nitrogen_BUN_serum_plasma': "Blood Urea Nitrogen",
    'bilirubin_total_serum_plasma': "Total Bilirubin",
    'ast_serum_plasma': "Aspartate Aminotransferase",
    'alt_serum_plasma': "Alanine Aminotransferase",
    'alkaline_phosphatase_ALP_serum_plasma': "Alkaline Phosphatase",
    'protein_total_serum_plasma': "Total Protein",
    'hemoglobin_blood': "Hemoglobin",
    'glucose_serum_plasma': "Blood Glucose",
    'monocytes_percent_blood_auto': "Monocytes",
    'calcium_serum_plasma': "Serum/Plasma Calcium",
    'sodium_serum_plasma': "Serum/Plasma Sodium",
    'potassium_serum_plasma': "Serum/Plasma Potassium",
    'rbc_count_blood': "Red Blood Cell Count",

    'mchc_auto': "Mean Corpuscular Hemoglobin Concentration",
    'mch_auto': "Mean Corpuscular Hemoglobin",
    'chloride_serum_plasma': "Serum/Plasma Chloride",
    'neutrophils_blood_auto': "Blood Neutrophils",
    'basophils_blood_auto': "Blood Basophils",
    'eosinophils_blood_auto': "Blood Eosinophils",
    'albumin_serum_plasma': "Serum/Plasma Albumin",

    'carbon_dioxide_total_serum_plasma': "Serum/Plasma Total Carbon Dioxide",
    'urea_nitrogen_creatinine_serum_plasma': "BUN/Creatinine Ratio",
    'mcv_auto': "Mean Corpuscular Volume",

}

medical_unit = {
    "NBPd": "mmHg",
    "FiO2": "%",
    "Glucose": "mg/dL",
    "HR": "bpm",
    "Height": "inch",
    "NBPm": "mmHg",
    "SpO2": "%",
    "RR": "breaths per minute",
    "NBPs": "mmHg",
    "Temp_F": "degree Fahrenheit",
    "Weight": "kg",
    "PH": "",

    "creatinine_serum_plasma": "mg/dL",
    "urea_nitrogen_BUN_serum_plasma": "mg/dL",
    "bilirubin_total_serum_plasma": "mg/dL",
    "ast_serum_plasma": "U/L",
    "alt_serum_plasma": "U/L",
    "alkaline_phosphatase_ALP_serum_plasma": "U/L",
    "protein_total_serum_plasma": "g/dL",
    "hemoglobin_blood": "g/dL",
    "glucose_serum_plasma": "mg/dL",
    "monocytes_percent_blood_auto": "×10³/µL",
    "calcium_serum_plasma": "mg/dL",
    "sodium_serum_plasma": "mmol/L",
    "potassium_serum_plasma": "mmol/L",
    "rbc_count_blood": "×10⁶/µL",

    'mchc_auto': "g/dL",
    'mch_auto': "pg/cell",
    'chloride_serum_plasma': "mmol/L",
    'neutrophils_blood_auto': "×10³/µL",
    'basophils_blood_auto': "×10³/µL",
    'eosinophils_blood_auto': "×10³/µL",
    'albumin_serum_plasma': "g/dL",


    "carbon_dioxide_total_serum_plasma": "mmol/L",
    "urea_nitrogen_creatinine_serum_plasma": "",
    "mcv_auto": "fL",
}

medical_standard = {
    "NBPd": [60, 80],                    # 60-80 mmHg
    "FiO2": [21, 22],                  # about 21%
    "Glucose": [70, 100],               # 70–100 mg/dL
    "HR": [60, 100],                    # 60–100 bpm
    "NBPm": [70, 100],                   # 70-100 mmHg
    "SpO2": [95, 100],                  # 95–100%
    "RR": [15, 18],                     # 15–18 breaths/min
    "NBPs": [90, 120],                   # 90-120 mmHg
    "Temp_F": [97, 99],                 # 97–99 °F
    "PH": [7.35, 7.45],                  # 7.35–7.45

    "creatinine_serum_plasma": [0.6, 1.3],          # mg/dL
    "urea_nitrogen_BUN_serum_plasma": [5, 22],      # mg/dL
    "bilirubin_total_serum_plasma": [0.1, 1.2],     # mg/dL
    "ast_serum_plasma": [13, 40],                   # U/L
    "alt_serum_plasma": [19, 33],                    # U/L
    "alkaline_phosphatase_ALP_serum_plasma": [40, 147],  # U/L
    "protein_total_serum_plasma": [6.0, 8.3],       # g/dL
    "hemoglobin_blood": [11.3, 17.0],               # g/dL (combined male/female normal range)
    "glucose_serum_plasma": [70, 99],               # mg/dL (fasting)
    "monocytes_percent_blood_auto": [0.2, 0.8],         # ×10³/µL
    "calcium_serum_plasma": [8.5, 10.2],            # mg/dL
    "sodium_serum_plasma": [135, 145],              # mmol/L
    "potassium_serum_plasma": [3.5, 5.1],           # mmol/L
    "rbc_count_blood": [4.2, 5.9],                  # ×10⁶/µL (combined male/female) 10*6/uL

    "mchc_auto": [32, 36],               # g/dL
    "mch_auto": [27, 33],               # pg/cell
    "chloride_serum_plasma": [98, 106], # mmol/L
    "neutrophils_blood_auto": [1.8, 7.7],  # ×10³/µL
    "basophils_blood_auto": [0.0, 0.2],   # ×10³/µL
    "eosinophils_blood_auto": [0.02, 0.25], # ×10³/µL
    "albumin_serum_plasma": [3.5, 5.5],   # g/dL

    "carbon_dioxide_total_serum_plasma": [23, 29], # mmol/L
    "urea_nitrogen_creatinine_serum_plasma": [10, 20],   # BUN/Creatinine Ratio
    "mcv_auto": [80, 100],                  # fL
}


medical_standard_for_icu = {
    "NBPd": "from 50 to 80 mmHg",
    "FiO2": "from 30 to 100%",
    "Glucose": "from 140 to 180 mg/dL",
    "HR": "from 60 to 100 bpm",
    "Height": "inch (patient characteristic; not dynamically monitored)",
    "NBPm": "from 65 to 100 mmHg",
    "SpO2": "from 92 to 100%",
    "RR": "from 12 to 24 breaths per minute",
    "NBPs": "from 90 to 140 mmHg",
    "Temp_F": "from 97 to 100.4°F",
    "Weight": "kg (patient characteristic; not dynamically monitored)",
    "PH": "from 7.30 to 7.45",

    "creatinine_serum_plasma": "from 0.6 to 1.3 mg/dL",
    "urea_nitrogen_BUN_serum_plasma": "from 5 to 22 mg/dL",
    "ast_serum_plasma": "from 10 to 40 U/L",
    "alt_serum_plasma": "from 7 to 55 U/L",
    "alkaline_phosphatase_ALP_serum_plasma": "from 40 to 147 U/L",
    "bilirubin_total_serum_plasma": "from 0.1 to 1.2 mg/dL",
    "monocytes_percent_blood_auto": "from 0.2 to 0.8 ×10³/µL",
    "protein_total_serum_plasma": "from 6.0 to 8.3 g/dL",
    "hemoglobin_blood": "from 11.3 to 17.0 g/dL",
    "glucose_serum_plasma": "from 70 to 99 mg/dL",
    "calcium_serum_plasma": "from 8.5 to 10.2 mg/dL",
    "sodium_serum_plasma": "from 135 to 145 mmol/L",
    "potassium_serum_plasma": "from 3.5 to 5.1 mmol/L",
    "rbc_count_blood": "from 4.2 to 5.9 ×10⁶/µL",

    "mchc_auto": "from 32 to 36 g/dL",
    "mch_auto": "from 27 to 33 pg/cell",
    "chloride_serum_plasma": "from 98 to 106 mmol/L",
    "neutrophils_blood_auto": "from 1.8 to 7.7 ×10³/µL",
    "basophils_blood_auto": "from 0.0 to 0.2 ×10³/µL",
    "eosinophils_blood_auto": "from 0.02 to 0.25 ×10³/µL",
    "albumin_serum_plasma": "from 3.5 to 5.5 g/dL",

    "carbon_dioxide_total_serum_plasma": "from 23 to 29 mmol/L",
    "urea_nitrogen_creatinine_serum_plasma": "from 10 to 20",   
    "mcv_auto": "from 80 to 100 fL",

}


