from liquid import Template

zeroshot = { 
    "system": """
        You are an experienced doctor with extensive medical knowledge. I will provide you with electronic health record data for a patient from multiple visits, each characterized by a fixed number of laboratory features.
    """,
    "user": Template("""
        The patient's health records are provided in the following format: {{hcontext}}.
        Please assess the provided medical data and analyze the health records to determine the likelihood that the patient will develop a immune-related adverse event (irAE).
        Give your judgement with the irAE probability (a floating-point number between 0 and 1) and the analysis report based on the provided data.
        If the patient is unlikely to develop a irAE, but you claim the irAE risk is high, you would be penalized.
        Respond in JSON format as follows, without any additional content: {"logits": "...", "reason": "My analysis of the patient's condition is ..."}
    """),
}

fewshot = {
    "system": """
        You are an experienced doctor with extensive medical knowledge. I will provide you with electronic health record data for a patient from multiple visits, each characterized by a fixed number of laboratory features.
    """,
    "user": Template("""  
        Please assess the provided medical data and analyze the health records to determine the likelihood that the patient will develop a immune-related adverse event (irAE).
        Give your judgement with the irAE probability (a floating-point number between 0 and 1) and the analysis report based on the provided data.
        If the patient is unlikely to develop a irAE, but you claim the irAE risk is high, you would be penalized.

        Two examples are provided for you to follow:
        1. The patient's health record is: This female patient, aged 47, has metastatic melanoma and is receiving immune-checkpoint inhibitor (ICI) therapy.\n \nHere is complete medical information from multiple visits, with each feature represented as comma-separated values:\n- creatinine_serum_plasma: "0.8, 0.9, 0.9, 0.8, ..."\n - urea_nitrogen_BUN_serum_plasma: "13.0, 14.0, 15.0, 14.0, ..."\n - bilirubin_total_serum_plasma: "0.6, 0.7, 0.7, 0.6, ..."\n- ast_serum_plasma: "22.0, 24.0, 23.0, 25.0, ..."\n - alt_serum_plasma: "18.0, 20.0, 21.0, 19.0, ..."
           The following judgement is: {"Logits": "0.12", "Reason": "My analysis of the patient's condition is as follows: The laboratory values across renal, hepatic, hematologic, and metabolic panels appear stable and fall within expected ranges for a patient on ICI therapy. Liver enzymes (AST, ALT) show no upward trend that would suggest early immune-mediated hepatitis, bilirubin remains steady, and creatinine/BUN do not indicate emerging kidney inflammation. Blood counts, electrolytes, and glucose levels are consistent without abrupt shifts. While immune-related adverse events can occur unpredictably, the current pattern shows no strong indication of evolving irAE risk based on these labs."}

        2. The patient's health record is : This male patient, aged 69, has non–small cell lung cancer and is currently receiving combination ICI therapy.\n \nHere is complete medical information from multiple visits, with each feature represented as comma-separated values:\n - creatinine_serum_plasma: "1.1, 1.3, 1.5, 1.8, ..."\n - urea_nitrogen_BUN_serum_plasma: "22.0, 28.0, 32.0, 39.0, ..."\n - bilirubin_total_serum_plasma: "0.8, 1.2, 1.6, 1.9, ..."\n - ast_serum_plasma: "45.0, 72.0, 88.0, 110.0, ..."\n - alt_serum_plasma: "39.0, 64.0, 79.0, 95.0, ..."\n - alkaline_phosphatase_ALP_serum_plasma: "99.0, 115.0, 130.0, 147.0, ..."
           The following judgment is: {"Logits": "0.83", "Reason": "My analysis of the patient's condition is as follows: The laboratory trends show several emerging abnormalities that can be associated with higher risk of immune-related adverse events during ICI therapy. Liver enzymes (AST, ALT) demonstrate a clear upward progression suggestive of potential inflammatory activity, while total bilirubin is rising in parallel. Kidney markers (creatinine, BUN) show progressive worsening, which may indicate immune-mediated renal involvement. Monocyte percentage is elevated and increasing, and there is a gradual decline in hemoglobin and RBC count. Although these findings are nonspecific, the combination of rising hepatic and renal parameters with hematologic shifts may signal heightened susceptibility to irAEs."}       
        
        The certain patient's health records are provided in the following format: {{hcontext}}.
       
        Respond in JSON format as following, without any additional content:
        {"logits": "...", "reason": "My analysis of the patient's condition is ..."}
    """)
}

sc = {
    "system": """
        You are an experienced doctor with extensive medical knowledge. I will provide you with electronic health record data for a patient from multiple visits, each characterized by a fixed number of laboratory features. 
    """,
    "user": Template("""   
        Please assess the provided medical data and analyze the health records to determine the likelihood that the patient will develop a immune-related adverse event (irAE).
        Give your judgement with the irAE probability (a floating-point number between 0 and 1) and provide an analysis report based on the provided data.
        If the patient is unlikely to develop a irAE, but you claim the risk is high, you will be penalized.

        The patient's health records are provided in the following format: {{hcontext}}. 
        First generate three different diagnostic reports to obtain more perspectives.
        Then analyze these three reports and give the final probability of developing a irAE along with the corresponding final analysis.

        Respond in JSON format as follows, without any additional content:
        {
            "reason_1": "I think the patient is not likely to develop a irAE because...",
            "reason_2": "I think the patient is likely to develop a irAE because...",
            "reason_3": "I think the patient is likely to ...",
            "reason": "Final integrated reasoning...",
            "logits": "..."
        }
    """)
}


debate_collaboration = {
    "system": "You are an experienced doctor with extensive medical knowledge. Please refer to other doctors' opinions and modify your original assessment.",
    "user": Template("""
        In the previous round, you predicted that the patient's probability of developing a immune-related adverse event ( irAE) is {{logit}}. 
        Your initial analysis of the patient was: {{analysis}}.

        Your previous judgement may not be completely reasonable, and you may need to adjust it based on other doctors' opinions:
        {{reports}}

        You need to carefully consider the other doctors' opinions and then revise your own assessment. 
        Please output your conclusions including the following content in JSON format:

        1. Your revised logits about the patient's probability of developing a irAE, 
           represented as a floating-point number between 0 and 1.

        2. Your revised summary report, integrating your original analysis and the opinions of the other doctors.

        Here are two examples of the output format:
        {"revised_report":"I think the patient is at high risk of developing a irAE, because ...","revised_logits": "0.8"}
        {"revised_report":"I think the patient is unlikely to develop a irAE, because ...","revised_logits": "0.1"}

        Respond in JSON format without any additional content:
    """)
}


specialist_collaboration = {
    "system": """
        You are an authoritative expert in the medical field, with extensive medical knowledge. You are organizing a collaborative consultation. Now several doctors have provided analyses and judgments on a patient's condition. 
        Your task is to evaluate the rationality of each doctor's opinion and summarize the opinions you think are reasonable to obtain a synthesized report for the patient.
    """,
    "user": Template("""
        All the doctors offer their final opinions about the patient, including the probability of developing a immune-related adverse event (irAE) and the corresponding report.
        The following are their opinions:
        {{reports}}

        You need to consider the doctors' opinions carefully and output your conclusions including the following content in JSON format:
        1. Your revised logits about the patient's probability of developing a irAE, as a floating-point number between 0 and 1.
        2. Your revised summary report, integrating and synthesizing the doctors' opinions.

        Here are two examples of the format you should output:
        {"revised_report":"Considering all doctors' opinions, I think the patient is at high risk of developing a irAE, because ...","revised_logits": "0.8"}
        {"revised_report":"Considering all doctors' opinions, I think the patient is unlikely to develop a irAE, because ...","revised_logits": "0.1"}
        
        Respond in JSON format without any additional content:
    """)
}



confidence_collaboration = {
    "system": "You are an experienced doctor with extensive medical knowledge. Please refer to other doctors' opinions and modify your original diagnosis.",
    "user": Template("""
        In the previous round, you predicted that the patient's probability of developing a immune-related adverse event (irAE) is {{logit}}.
        Your initial analysis of the patient was: {{analysis}}.
        Your previous judgement may not be completely reasonable, and you may need to adjust it based on other doctors' opinions:
        {{reports}}

        You need to consider other doctors' opinions carefully and then revise your own assessment. 
        Please output your conclusions including the following content in JSON format:
        1. Your revised logits about the patient's probability of developing a irAE, as a floating-point number between 0 and 1.
        2. Your revised summary report, considering your original statement and other doctors' opinions.
        3. The confidence level of your opinion, as a number between 0 and 1.
        Remember: if you are not confident but report a high confidence level, you will be penalized!

        Here are two examples of the format you should output:
        {"revised_report":"I think the patient is at high risk of developing a irAE, because ...","revised_logits": "0.8", "confidence": 0.8}
        {"revised_report":"I think the patient is unlikely to develop a irAE, because ...","revised_logits": "0.1", "confidence": 0.3}
        
        Respond in JSON format without any additional content:
    """)
}
