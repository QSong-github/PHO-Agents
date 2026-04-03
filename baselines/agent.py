from typing import List, Dict
import json
import time
import numpy as np

from ehr_agents.agents_framework import Agent, extract_and_parse_json
from ehr_agents.data_agent import ContextBuilder
from baselines.prompt_template import load_prompt_template


class LLMAgent(Agent):
    def __init__(self, config, dataset_name, ehr_model_name, mode="test", llm_name="llama-3.3-70b-instruct", role="doctor"):
        super().__init__(role, llm_name)
        
        self.ehr_task = config['ehr_task']
        self.context_builder = ContextBuilder(dataset_name=dataset_name, model_name=ehr_model_name, mode=mode,task=self.ehr_task)
        self.error_pids = []

        template = load_prompt_template(dataset_name)
        self.set_prompt_template(template)

    def single_llm_analysis(self, patient_index, patient_id, save_file, type):
        _, _, healthcare_context = self.context_builder.generate_context(patient_index, patient_id)
        self.patient_info = healthcare_context
        
        if type=="zeroshot":
            system_prompt = self.prompt_template.zeroshot["system"]
            user_prompt = self.prompt_template.zeroshot["user"].render(hcontext=healthcare_context)
        elif type=="fewshot":
            system_prompt = self.prompt_template.fewshot["system"]
            user_prompt = self.prompt_template.fewshot['user'].render(hcontext=healthcare_context)
        elif type=="sc":
            system_prompt = self.prompt_template.sc["system"]
            user_prompt = self.prompt_template.sc['user'].render(hcontext=healthcare_context)
        else:
            raise ValueError("type must be one of 'zero shot', 'few shot', 'self consistency'")

        ans = self.invoke(messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ])
        
        if ans['reason'] == "No valid JSON content found.":
            self.error_pids.append(patient_id)

        self.latest_analysis = ans["reason"]
        self.latest_logits = ans["logits"]    

        with open(save_file, "w") as f:
            f.write(user_prompt)

        return ans, healthcare_context

    def get_error_pids(self):
        if self.error_pids is None:
            return []


    def meta_judge(self, doctor_responses):
        system_prompt = self.prompt_template.specialist_collaboration['system']
        user_prompt = self.prompt_template.specialist_collaboration['user'].render(reports=doctor_responses)

        ans = self.invoke(messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ])
        
        self.latest_logits = ans["revised_logits"]
        self.latest_analysis = ans["revised_report"]
        return ans
        
    def simple_collaboration(self, other_opinions: List[str],type: str) -> Dict[str, str]:
        if type=="debate":
            system_prompt = self.prompt_template.debate_collaboration['system']
            user_prompt = self.prompt_template.debate_collaboration['user'].render(logit=self.latest_logits, analysis=self.latest_analysis, reports=other_opinions)
        elif type=="specialist":
            system_prompt = self.prompt_template.specialist_collaboration['system']
            user_prompt = self.prompt_template.specialist_collaboration['user'].render(logit=self.latest_logits, analysis=self.latest_analysis, reports=other_opinions)
        elif type=="confidence":
            system_prompt = self.prompt_template.confidence_collaboration['system']
            user_prompt = self.prompt_template.confidence_collaboration['user'].render(logit=self.latest_logits, analysis=self.latest_analysis, reports=other_opinions) 
        else:
            raise ValueError("type must be one of 'debate', 'specialist', 'confidence'")
                   
        ans = self.invoke(messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ])
        
        self.latest_logits = ans["revised_logits"]
        self.latest_analysis = ans["revised_report"]
        return ans

    def invoke(self, messages: List[Dict[str, str]]) -> Dict[str, str]:
        start = time.time()
        try:
            response = self.client.chat.completions.create(
                model=self.llm_name,
                messages=messages,
                stream=False
            )
            content = response.choices[0].message.content
            ans = extract_and_parse_json(content)
        except Exception as e:
            raise e
        end = time.time()
        print(f"Agent time cost: {end - start:.2f}s.")
        return ans
    


class SimpleCollaboration():
    def __init__(self, doctor_agents: List[LLMAgent], meta_agent: LLMAgent, analysis: List[str], save_dir: str, doctor_num: int=2, max_round: int=2,type="debate"):
        self.doctor_responses = analysis
        self.doctor_num = doctor_num
        self.doctor_agents = doctor_agents
        self.meta_agent = meta_agent
        self.max_round = max_round
        self.now_round = 0
        self.save_dir = save_dir
        self.type=type

    def get_doctor_opinions(self,doctor_responses):
        doctor_opinions = []
        for i in range(len(doctor_responses)):
            logits = "This doctor thinks the death rate of the patient is "+ str(doctor_responses[i]['revised_logits'])+". "
            reasons = "The reason to support his judgement is: "+doctor_responses[i]['revised_report']
            doctor_opinions.append(logits+reasons)
        return doctor_opinions
    
    def collaborate(self):
        result={}
        while self.now_round < self.max_round:
            new_responses = []
            new_results = []
            self.now_round += 1
            for i, doctor in enumerate(self.doctor_agents):
                analysis = []
                for j in range(len(self.doctor_responses)):
                    if i == j:
                        continue
                    analysis.append(self.doctor_responses[j])
                
                response = doctor.simple_collaboration(analysis,type=self.type)
                new_responses.append(response["revised_report"])
                new_results.append(response)
                json.dump(response, open(f"{self.save_dir}/doctor{i}_round{self.now_round}_analysis.json", "w"))
            self.doctor_responses = new_responses
            self.doctor_results = new_results
            
        # if self.now_round == self.max_round:
        #     print("No agreement has been reached")
        
        self.now_round = 0
                
        if self.type == "debate":
            result['logits']=np.mean([float(response['revised_logits']) for response in self.doctor_results])
            result['reasons']=[response['revised_report'] for response in self.doctor_results]
        elif self.type == "confidence":
            confidence_weights = [float(response['confidence']) for response in self.doctor_results]
            confidence_weights = np.array(confidence_weights)/np.sum(confidence_weights)
            logits = [float(response['revised_logits']) for response in self.doctor_results]
            result['logits'] = np.sum(np.dot(confidence_weights, logits))
            result['reasons']=[response['revised_report'] for response in self.doctor_results]
            result['confidence'] = [response['confidence'] for response in self.doctor_results]
        elif self.type == "specialist":
            doctor_opinions = self.get_doctor_opinions(self.doctor_results)
            result_meta=self.meta_agent.meta_judge(doctor_opinions)
            result['logits'] = result_meta['revised_logits']
            result['reasons'] = result_meta['revised_report']
        else:
            raise ValueError("Invalid type")
        
        return result, self.now_round