from typing import List, Dict
import re
import json
import time
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
)

from ehr_agents.agents_framework import *
from ehr_agents.data_agent import ContextBuilder
from ehr_agents.config import *
from ehr_agents.prompt_template import load_prompt_template



class Agent:
    def __init__(self, role, llm_name= "llama-3.3-70b-instruct"):
        self.role = role
        self.llm_name = llm_name
        self.prompt_template = None

        # Set the llm_config according to your api_key and your need.
        if self.llm_name in ["llama-3.1-70b-instruct", "llama-3.3-70b-instruct"]:
            self.llm_config = llama_config
        elif self.llm_name == "gpt-4o-mini":
            self.llm_config = gpt_config
        else:
            raise ValueError(f"Unsupported model: {self.llm_name}")

        self.client = OpenAI(
            api_key=self.llm_config["api_key"], 
            base_url=self.llm_config["api_base"]
        )
    
    def set_prompt_template(self, prompt_template):
        self.prompt_template = prompt_template


class DoctorAgent(Agent):
    def __init__(self, config, index, retrieval_system, role="doctor"):
        super().__init__(role, config["llm_name"])
        self.index = index
        self.dataset_name = config['ehr_dataset_name']
        self.ehr_task = config['ehr_task']
        self.ehr_model_name = config['ehr_model_names'][0]
        self.mode = config['mode']
        self.retrieval_system = retrieval_system
        self.context_builder = ContextBuilder(dataset_name=self.dataset_name, task=self.ehr_task, model_name=self.ehr_model_name, mode=self.mode)

        template = load_prompt_template(self.dataset_name)
        self.set_prompt_template(template)

    def analysis(self, patient_index: int, patient_id: int) -> tuple[Dict[str, str], str, int, int]:
        basic_context, subcontext, healthcare_context = self.context_builder.generate_context(patient_index, patient_id)
        context = self.retrieve(subcontext)
        self.patient_info = healthcare_context

        system_prompt = self.prompt_template.doctor_review_system
        user_prompt = self.prompt_template.doctor_review_user.render(context=context, hcontext=healthcare_context)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        ans, prompt_token, completion_token = self.invoke(messages=messages)
        self.latest_analysis = ans["analysis"]
        self.initial_analysis = ans["analysis"]

        return ans, basic_context, messages, prompt_token, completion_token

    def collaboration(self, leader_opinion, leader_report) -> tuple[Dict[str, str], int, int]:
        """Doctor agent collaboration with leader agent.

        Returns:
            Dict[str, str | float]: {
                "answer": agree / disagree.
                "confidence": a float number between 0 and 1.
                "reason": doctor agent output part.
                "evidences": doctors' new rag documents.
            }
        """
        context = self.retrieve(self.latest_analysis)

        system_prompt = self.prompt_template.doctor_collaboration_system
        user_prompt = self.prompt_template.doctor_collaboration_user.render(context=context, analysis=self.latest_analysis, opinion=leader_opinion, report=leader_report)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        ans, prompt_token, completion_token = self.invoke(messages=messages)
        self.latest_analysis = ans["reason"] + ("\n".join(ans["evidences"]) if "evidences" in ans else "")
        return ans, messages, prompt_token, completion_token

    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
    def invoke(self, messages: List[Dict[str, str]]) -> Dict[str, str]:
        start = time.time()
        try:
            response = self.client.chat.completions.create(
                model=self.llm_name,
                messages=messages,
                stream=False
            )
            content = response.choices[0].message.content
            prompt_token = response.usage.prompt_tokens
            completion_token = response.usage.completion_tokens
            ans = extract_and_parse_json(content)
        except Exception as e:
            raise e
        end = time.time()
        print(f"DoctorAgent time cost: {end - start:.2f}s.")
        return ans, prompt_token, completion_token

    def retrieve(self, question, k=1):
        retrieve_texts, _, _ = self.retrieval_system.retrieve(question, k=k)
        if self.index == 0: # Protocol 
            contexts = ["Document [{:d}] (Title: {:s}) {:s}".format(idx + 1, retrieve_texts[idx]["t"], retrieve_texts[idx]["c"]) for idx in range(len(retrieve_texts))]
        else: # PubMed & MSD
            contexts = ["Document [{:d}] (Title: {:s}) {:s}".format(idx + 1, retrieve_texts[idx]["t"], retrieve_texts[idx]["c"]) for idx in range(len(retrieve_texts))]
        context = "\n".join(contexts)
        return context

class LeaderAgent(Agent):
    def __init__(self, role="leader", llm_name="llama-3.3-70b-instruct"):
        super().__init__(role, llm_name)
        self.current_report = ""
        self.basic_info = None
    
    def init_from_doctor(self, doctor_agent):
        self.set_prompt_template(doctor_agent.prompt_template)

    def set_basic_info(self, patient_info: str) -> None:
        self.basic_info = patient_info

    def generate_doctors_prompt(self, doctor_responses: List[Dict], is_initial=False) -> str:
        responses = ""
        for idx, res in enumerate(doctor_responses):
            if is_initial:
                if 'evidences' in res:
                    evidence = res['evidences']
                    if not isinstance(evidence[0], str):
                        evidence = list(map(str, evidence))
                    evidence = '\n'.join(evidence)
                else:
                    evidence = ""
                response = self.prompt_template.initial_doctor_summary.render(diagnosis=res['risk_prob'], analysis=res['analysis'], evidence=evidence)
            else:
                documents = '\n'.join(res['evidences']) if 'evidences' in res else ""
                if 'confidence' not in res or int(res['confidence']) == 1:
                    response = self.prompt_template.doctor_low_confidence.render(reason=res['reason'], opinion=res['answer'], documents=documents)
                elif int(res['confidence']) == 2:
                    response = self.prompt_template.doctor_moderate_confidence.render(reason=res['reason'], opinion=res['answer'], documents=documents)
                elif int(res['confidence']) == 3:
                    response = self.prompt_template.doctor_high_confidence.render(reason=res['reason'], opinion=res['answer'], documents=documents)
                else:
                    print(f"Doctor Confidence Error: {res['confidence']}!")
            response = "Doctor " + str(idx + 1) + "'s statement is as following:\n" + response + "\n"
            responses = responses + response
        return responses

    def extract_action_response(self, response: Dict):
        if "yes" in response['action'].lower():
            return 1
        elif "no" in response['action'].lower():
            return 0
        else:
            raise ValueError(f"Invalid action response: {response['action']}.")

    def next_action(self, doctor_responses) -> tuple[int, Dict[str, str], int, int]:
        action_user_prompt = self.generate_doctors_prompt(doctor_responses)
        messages = [
            {"role": "system", "content": self.prompt_template.action_system},
            {"role": "user", "content": self.prompt_template.action_user.render(opinions=action_user_prompt)}
        ]
        ans, prompt_token, completion_token = self.invoke(messages)
        action = self.extract_action_response(ans)
        return action, ans, messages, prompt_token, completion_token

    def summary(self, doctor_responses, is_initial=False) -> tuple[Dict[str, str], str, int, int]:
        """ 
        Basis:
        1. patient_info: Basic patient information
        2. doctor_answer: Processed doctor responses
        3. current_report: Summary of the previous round's medical record
        (agreed_evidence: List of accepted evidence)
        """
        doctors_answer_prompt = self.generate_doctors_prompt(doctor_responses, is_initial)
        if is_initial:
            messages = [
                {"role": "system", "content": self.prompt_template.meta_summary_system},
                {"role": "user", "content": self.prompt_template.meta_summary_user.render(patient_info=self.basic_info, doctor_info=doctors_answer_prompt)}
            ]
            ans, prompt_token, completion_token = self.invoke(messages)
            self.current_report = ans['answer'] + "\n" + ans['report']
            return ans, messages, prompt_token, completion_token
        else:
            messages = [
                {"role": "system", "content": self.prompt_template.collaborative_summary_system},
                {"role": "user", "content": self.prompt_template.collaborative_summary_user.render(doctor_info=doctors_answer_prompt, latest_info=self.current_report)}
            ]
            ans, prompt_token, completion_token = self.invoke(messages)
            action = self.extract_action_response(ans)
            self.current_report = ans['answer'] + "\n" + ans['report']
            return action, ans, messages, prompt_token, completion_token

    def generate_doctors_initial_prompt(self, doctor_responses: List[Dict]) -> str:
        responses = ""
        for idx in range(len(doctor_responses)):
            i = doctor_responses[idx]
            prompt = self.prompt_template.initial_doctor_for_revise.render(diagnosis=i['risk_prob'], analysis=i['analysis'])
            if idx < len(doctor_responses) - 1:
                response = "Doctor " + str(idx) + "'s statement is as following:\n" + prompt + "\n"
            else:
                response = "Doctor " + str(idx) + "'s statement is as following:\n" + prompt
            responses = responses + response
        return responses

    def revise_logits(self, doctor_initial_responses) -> tuple[Dict[str, str], int, int]:
        doctors_answer_prompt = self.generate_doctors_initial_prompt(doctor_initial_responses)
        messages = [
            {"role": "system", "content": self.prompt_template.revise_logits_system},
            {"role": "user", "content": self.prompt_template.revise_logits_user.render(doctor_info=doctors_answer_prompt, latest_info=self.current_report)}
        ]
        ans, prompt_token, completion_token = self.invoke(messages)
        return ans, messages, prompt_token, completion_token

    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
    def invoke(self, messages: List[Dict[str, str]]) -> Dict[str, str]:
        start = time.time()
        try:
            response = self.client.chat.completions.create(
                model=self.llm_name,
                messages=messages,
                stream=False
            )
            content = response.choices[0].message.content
            prompt_token = response.usage.prompt_tokens
            completion_token = response.usage.completion_tokens
            ans = extract_and_parse_json(content)
        except Exception as e:
            raise e
        end = time.time()
        print(f"MetaAgent time cost: {end - start:.2f}s.")
        return ans, prompt_token, completion_token


class Collaboration():
    def __init__(self, leader_agent: LeaderAgent, doctor_agents: List[DoctorAgent], leader_opinion: str, leader_report: str, save_dir: str, doctor_num: int = 3, max_round: int = 3):
        self.leader_opinion = leader_opinion
        self.leader_report = leader_report
        self.doctor_responses = []
        self.doctor_num = doctor_num
        self.leader_agent = leader_agent
        self.doctor_agents = doctor_agents
        self.max_round = max_round
        self.now_round = 0
        self.save_dir = save_dir

    def collaborate(self):
        assert len(self.doctor_responses) == 0 and self.now_round == 0
        prompt_tokens = 0
        completion_tokens = 0

        while self.now_round < self.max_round:
            self.now_round += 1
            self.doctor_responses = []

            def process_doctoragents(doctor_agent, i):
                response, messages, prompt_token, completion_token = doctor_agent.collaboration(self.leader_opinion, self.leader_report)
                self.doctor_responses.append(response)
                json.dump(response, open(f"{self.save_dir}/doctor{i + 1}_round{self.now_round}_review.json", "w"))
                json.dump(messages, open(f"{self.save_dir}/doctor{i + 1}_round{self.now_round}_review_messages.json", "w"))
                with open(f"{self.save_dir}/doctor{i + 1}_round{self.now_round}_review_userprompt.txt", "w") as f:
                    f.write(messages[1]["content"])
                return prompt_token, completion_token

            with ThreadPoolExecutor(max_workers=self.doctor_num) as executor:
                futures = [executor.submit(process_doctoragents, doctor_agent, i) for i, doctor_agent in enumerate(self.doctor_agents)]

                for future in futures:
                    prompt_token, completion_token = future.result()
                    prompt_tokens += prompt_token
                    completion_tokens += completion_token

            action, summary_content, messages, prompt_token, completion_token = self.leader_agent.summary(self.doctor_responses)
            json.dump(summary_content, open(f"{self.save_dir}/leader_round{self.now_round}_summary.json", "w"))
            json.dump(messages, open(f"{self.save_dir}/leader_round{self.now_round}_summary_messages.json", "w"))
            prompt_tokens += prompt_token
            completion_tokens += completion_token
            self.leader_opinion = summary_content["answer"]
            self.leader_report = summary_content["report"]

            if action == 0:
                break
            print("continue to next round")

        if self.now_round == self.max_round:
            print("No agreement has been reached")
        self.now_round = 0
        return self.leader_report, self.now_round, prompt_tokens, completion_tokens


def extract_and_parse_json(text: str):
    pattern_backticks = r'```json(.*?)```'
    match = re.search(pattern_backticks, text, re.DOTALL)
    if match:
        json_string = match.group(1).strip().replace("\n", "")
        try:
            return json.loads(json_string)
        except json.JSONDecodeError:
            print(json_string)
            raise ValueError("Invalid JSON content found in match1.")

    match = re.search(pattern_backticks, text.strip() + "\"]}```", re.DOTALL)
    if match:
        json_string = match.group(1).strip().replace("\n", "")
        try:
            return json.loads(json_string)
        except json.JSONDecodeError:
            print(json_string)
            raise ValueError("Invalid JSON content found in match 2.")

    pattern_json_object = r'\{.*?\}'
    match = re.search(pattern_json_object, text, re.DOTALL)
    if match:
        json_string = match.group(0).strip().replace("\n", "")
        try:
            return json.loads(json_string)
        except json.JSONDecodeError:
            print(json_string)
            raise ValueError("Invalid JSON content found in match 3.")

    raise ValueError("No valid JSON content found.")