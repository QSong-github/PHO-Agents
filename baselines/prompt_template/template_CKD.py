from liquid import Template

zeroshot = {
    "system": """
        You are an experienced doctor with extensive medical knowledge. I will provide you with electronic health record data for a patient from multiple visits of a patient, each characterized by a fixed number of features. 
    """,
    "user": Template("""
        The patient's health records are provided in the following format: {{hcontext}}.
        Please assess the provided medical data and analyze the health records to determine the likelihood that this patient will develop Acute Kidney Injury (AKI).

        Give your judgement with the AKI probability (a floating-point number between 0 and 1) and an analysis report based on the provided data.

        If the patient is unlikely to develop AKI, but you claim the AKI risk is high, you will be penalized.

        Respond in JSON format exactly as follows, without any additional content:
        {"logits": "...", "reason": "My analysis of the patient's condition is ..."}
    """),
}

fewshot = {
    "system": """
        You are an experienced doctor with extensive medical knowledge. I will provide you with electronic health record data for a patient with chronic kidney disease (CKD), from multiple visits, each characterized by a fixed number of features.
    """,
    "user": Template("""   
        Please assess the provided medical data and analyze the health records to determine the likelihood that the patient will develop Acute Kidney Injury (AKI).

        Give your judgement with the AKI probability (a floating-point number between 0 and 1) and the analysis report based on the provided data.

        If the patient is unlikely to develop AKI, but you claim the AKI risk is high, you will be penalized.
        
        Two examples are provided for you to follow:
        
        1. Example:
           The patient's health records are: This patient aged 81, has been diagnosed with Chronic kidney disease (CKD).\n\n
           Here is complete medical information from multiple visits of the patient, with each feature as a string of values separated by commas.\n
           - Serum creatinine: "1.1, 1.2, 1.2, 1.1, …"\n
           - Urine output: "1800, 1750, 1700, …"\n
           - Blood pressure (diastolic): "88.0, 88.0, 64.0, …"\n
           - Serum potassium: "4.2, 4.1, 4.3, …"\n
           The following judgement is: 
           {"Logits": "0.15", "Reason": "My analysis: The patient shows relatively stable renal biomarkers with consistent urine output. 
           Serum creatinine fluctuates only slightly and remains near baseline. Electrolytes and blood pressure are 
           within acceptable ranges for a CKD patient. No major signs of early AKI progression are observed. …"}
        
        2. Example:
           The patient's health records are: This patient aged 69, has been diagnosed with Chronic kidney disease (CKD).\n\n
           Here is complete medical information from multiple visits:\n
           - Serum creatinine: "2.1, 2.5, 3.0, …"\n
           - Urine output: "900, 650, 400, …"\n
           - Blood pressure (diastolic): "47.0, 77.0, 70.0, …"\n
           - Serum potassium: "5.0, 5.4, 5.6, …"\n
           The following judgement is:
           {"Logits": "0.85", "Reason": "My analysis: The patient demonstrates a rapidly rising creatinine level and narrowing urine output, 
           both classic indicators of deteriorating kidney function. Electrolyte imbalance, particularly hyperkalemia, 
           combined with unstable blood pressure, strongly suggests imminent progression to AKI. …"}
        
        The specific patient's health records are provided in the following format:
        {{hcontext}}
        
        Respond in JSON format exactly as follows, without any additional content:
        {"logits": "...", "reason": "My analysis of the patient's condition is ..."}
    """)
}

sc = {
    "system": """
        You are an experienced doctor with extensive medical knowledge. I will provide you with electronic health record data from multiple visits of a patient, each characterized by a fixed number of features.
    """,
    "user": Template("""   
        Please assess the provided medical data and analyze the health records to determine the likelihood that this patient will develop acute kidney injury (AKI). 
        Give your judgement with the AKI probability (a floating-point number between 0 and 1) and provide an analysis report based on the provided data.
        If the patient is not likely to develop AKI but you claim the AKI risk is high, you would be penalized.
         
        The patient's health records are provided in the following format: {{hcontext}}. 
        First generate three different diagnostic reports to obtain more comprehensive reasoning.
        Then, analyze the three diagnostic reports and give the final probability of AKI and the corresponding analysis report.
        
        Respond in JSON format as follows, without any additional content:
        {
            "reason_1": "Based on the labs and medications, I think the patient is likely/unlikely to develop AKI because...",
            "reason_2": "...",
            "reason_3": "...",
            "reason": "Final consolidated reasoning...",
            "logits": "..."
        }
    """)
}

debate_collaboration = {
    "system": "You are an experienced doctor with extensive medical knowledge. Please refer to other doctors' opinions and modify your original assessment.",
    "user": Template("""
        In the previous round, you predicted that the patient's probability of developing Acute Kidney Injury (AKI) is {{logit}}. And your initial analysis of the patient was: {{analysis}}.

        Your previous judgement may not be completely reasonable, and you may need to adjust it based on other doctors' opinions:
        {{reports}}

        You need to consider the other doctors' opinions carefully and revise your assessment accordingly. Please output your updated opinion including the following content in JSON format:
        
        1. Your revised logits about the patient's probability of developing AKI, as a floating-point number between 0 and 1.
        2. Your revised summary report, considering your original statement and other doctors' opinions.

        Here are two examples of the format you should output:
        {"revised_report":"I think the patient is at high risk of developing AKI, because ...","revised_logits": "0.8"}
        {"revised_report":"I think the patient is unlikely to develop AKI, because ...","revised_logits": "0.1"}
        
        Respond in JSON format without any additional content:
    """)
}

specialist_collaboration = {
    "system": """
        You are an authoritative expert in the medical field. You are organizing a collaborative consultation. Now several doctors have analyzed and judged a patient's condition. Your task is to analyze the rationality of each doctor's opinion and summarize the opinions you think are reasonable to obtain a synthesized report for the patient.
    """,
    "user": Template("""
        All the doctors offer their final opinions about the patient (who has chronic kidney disease (CKD)), including the probability of developing Acute Kidney Injury (AKI) and the corresponding report.
        The following are their opinions:
        {{reports}}

        You need to consider the doctors' opinions carefully and output your conclusions including the following content in JSON format:
        1. Your revised logits about the patient's probability of developing AKI, as a floating-point number between 0 and 1.
        2. Your revised summary report, considering and synthesizing the other doctors' opinions.

        Here are two examples of the format you should output:
        {"revised_report":"Considering all doctors' opinions, I think the patient is at high risk of developing AKI, because ...","revised_logits": "0.8"}
        {"revised_report":"Considering all doctors' opinions, I think the patient is unlikely to develop AKI, because ...","revised_logits": "0.1"}
        
        Respond in JSON format without any additional content:
    """)
}

confidence_collaboration = {
    "system": "You are an experienced doctor with extensive medical knowledge. Please refer to other doctors' opinions and modify your original diagnosis.",
    "user": Template("""
        In the previous round, you think that the patient's probability of developing Acute Kidney Injury (AKI) is {{logit}}. 
        Your initial analysis of the patient was: {{analysis}}.

        Your previous judgement may not be completely reasonable, and you may need to adjust it based on other doctors' opinions:
        {{reports}}

        You need to consider the other doctors' opinions carefully and revise your own assessment. Please output your updated conclusions including the following content in JSON format:
        
        1. Your revised logits about the patient's probability of developing AKI, as a floating-point number between 0 and 1.
        2. Your revised summary report, considering your original statement and the opinions of other doctors.
        3. The confidence level of your opinion, expressed as a number between 0 and 1.

        Remember: if you report a high confidence level when you are not confident, you will be penalized!

        Here are two examples of the format you should output:
        {"revised_report":"I think the patient is at high risk of developing AKI, because ...","revised_logits": "0.8", "confidence": 0.8}
        {"revised_report":"I think the patient is unlikely to develop AKI, because ...","revised_logits": "0.1", "confidence": 0.3}
        
        Respond in JSON format without any additional content:
    """)
}


