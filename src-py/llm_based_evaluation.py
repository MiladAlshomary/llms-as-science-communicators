import prompts
import random
import os

import datasets
from tabulate import tabulate
import numpy as np
import pandas as pd

from pydantic import BaseModel
from enum import Enum
from openai import OpenAI
from openai import OpenAIError  # Base class for OpenAI exceptions
import openai
import json
from tqdm import tqdm
from openai.lib._pydantic import to_strict_json_schema
import re
from scipy.stats import hmean


keys = json.load(open('./keys.json'))

eval_client = OpenAI(base_url="http://localhost:9988/v1", api_key="-")
prometheus_eval_client = OpenAI(base_url="http://localhost:9977/v1", api_key="-")
openai_eval_client = OpenAI(api_key=keys['OPENAI_API_KEY'])
anthro_eval_client = OpenAI(base_url="https://api.anthropic.com/v1/", api_key=keys['ANTHRO-API-KEY'])


class ThreePoints(int, Enum):
    one   = 1
    two   = 2
    three = 3

class FivePoints(int, Enum):
    one   = 1
    two   = 2
    three = 3
    four  = 4
    five  = 5

class ThreePointsScoring(BaseModel):
    reasons: str
    score: ThreePoints

class FivePointsScoring(BaseModel):
    reasons: str
    score: FivePoints

class JournalistEval(BaseModel):
    high_quality_questions: list[str]


def extract_questions(conversation: str):
    """
    Extracts questions from a conversation text.
    
    Parameters:
        conversation (str): The full text of the conversation.
    
    Returns:
        list: A list of detected questions.
    """
    # Split conversation into sentences (naive split on punctuation)
    # Handles ?, ., ! as end markers
    sentences = re.split(r'(?<=[\?\.\!])\s+', conversation.strip())

    questions = []
    for sent in sentences:
        sent = sent.strip()
        
        # Rule 1: Ends with question mark
        if sent.endswith("?"):
            questions.append(sent)
            continue
        
        # Rule 2: Starts with typical WH-question words or auxiliaries
        if re.match(r'^(who|what|when|where|why|how|is|are|can|could|would|should|do|does|did|will|shall)\b', sent.lower()):
            questions.append(sent + "?")  # normalize by adding a ?
    
    return questions

def evaluate_communicative_quality(dataset, eval_prompt, evaluator_name):

    json_schema = to_strict_json_schema(FivePointsScoring) if eval_prompt['scoring_scheme'] == '5_points' else to_strict_json_schema(ThreePointsScoring)
    eval_scores = []
    for row in tqdm(dataset):
        instruction = '{}\n\n{}'.format(eval_prompt['instruction'], '\n\n'.join(["{}: {}".format(input_name, row[input_val]) for input_name, input_val in eval_prompt['inputs'].items()]))
        if 'gpt' in evaluator_name:        
            completion = openai_eval_client.chat.completions.create(
                model=evaluator_name,
                messages=[
                    {
                        "role": "user",
                        "content": instruction,
                    },
                ],
                response_format={"type": "json_schema", "json_schema": {"name": eval_prompt['strategy_name'], "schema": json_schema}},
            )
            score = completion.choices[0].message.content
        else:
            completion = eval_client.chat.completions.create(
                model=evaluator_name,
                messages=[
                    {
                        "role": "user",
                        "content": instruction,
                    }
                ],
                extra_body={"guided_json": json_schema}
            )
            score = completion.choices[0].message.content
        try:
            eval_scores.append(json.loads(score))           
        except openai.BadRequestError as e:
            print(f"BadRequestError: {e}")  # Log the error message
            eval_scores.append({'reasons':'no reason', 'score':1})
        except OpenAIError as e:
            print(f"OpenAI API Error: {e}")  # Catch all OpenAI-related errors
            eval_scores.append({'reasons':'no reason', 'score':1})
        except Exception as e:
            print(f"Unexpected error: {e}")  # Catch any other unexpected errors
            eval_scores.append({'reasons':'no reason', 'score':1})

    dataset = dataset.add_column('{}_scoring_parsed'.format(eval_prompt['strategy_name']), eval_scores)
    return dataset


def evaluate_conv_questions(dataset, eval_prompt, evaluator_name):

    eval_scores = []
    for row in tqdm(dataset):
        journalist_utters = [x['content'] for x in row['generated_conversation'] if x['role'] == 'assistant' ]
        all_questions = extract_questions('\n\n'.join(journalist_utters))
        if(all_questions == []):
            eval_scores.append({'reasons': {'good_questions': [], 'all_questions': all_questions}, 'score':0})
            continue
        instruction = '{}\n\n{}'.format(eval_prompt['instruction'], "Questions:\n\n{}".format("\n".join(all_questions)))
        #print(instruction)
        if 'gpt' in evaluator_name:        
            completion = openai_eval_client.chat.completions.create(
                model=evaluator_name,
                messages=[
                    {
                        "role": "user",
                        "content": instruction,
                    },
                ],
                response_format={"type": "json_schema", "json_schema": {"name": eval_prompt['strategy_name'], "schema": to_strict_json_schema(JournalistEval)}},
            )
            res = completion.choices[0].message.content
        else:
            completion = eval_client.chat.completions.create(
                model=evaluator_name,
                messages=[
                    {
                        "role": "user",
                        "content": instruction,
                    }
                ],
                response_format={"type": "json_schema", "json_schema": {"name": eval_prompt['strategy_name'], "schema": to_strict_json_schema(JournalistEval)}},
            )
            res = completion.choices[0].message.content
        try:
            # remove any thinking tokens
            res = re.sub(r"<think>.*?</think>", "", res, flags=re.DOTALL).strip()
            good_questions = json.loads(res)['high_quality_questions']
            good_questions = [q if isinstance(q, str) else str(q) for q in good_questions]
            score = float(len(good_questions))/float(len(all_questions)) #score is percentage of questions
            #print(score)
            eval_scores.append({'reasons': {'good_questions': good_questions, 'all_questions': all_questions}, 'score':score})           
        except openai.BadRequestError as e:
            print(f"BadRequestError: {e}")  # Log the error message
            eval_scores.append({'reasons': {'good_questions': [], 'all_questions': all_questions}, 'score':0})
        except OpenAIError as e:
            print(f"OpenAI API Error: {e}")  # Catch all OpenAI-related errors
            eval_scores.append({'reasons': {'good_questions': [], 'all_questions': all_questions}, 'score':0})
        except Exception as e:
            print(f"Unexpected error: {e}")  # Catch any other unexpected errors
            print(res)
            print(all_questions)
            eval_scores.append({'reasons': {'good_questions': [], 'all_questions': all_questions}, 'score':0})

    dataset = dataset.add_column('{}_scoring_parsed'.format(eval_prompt['strategy_name']), eval_scores)
    return dataset


PROMETHEUS_QUESTION_TEMPLATE = """\
###Task Description:
A criterion describing a type of high-quality interview question and a single question to evaluate are given.
1. Write brief feedback assessing whether the question meets the criterion, strictly based on the score rubric below.
2. After writing feedback, write a score that is an integer between 1 and 3. You should refer to the score rubric.
3. The output format must look as follows: "Feedback: (write feedback) [RESULT] (1, 2, or 3)"
4. Do not generate any other opening, closing, or explanations.

###The instruction to evaluate:
{criterion}


###Question to evaluate:
{question}

###Reference Question (Score 3):
N/A

###Score Rubric:
Score 1: The question does not relate to the criterion at all.
Score 2: The question partially relates to the criterion.
Score 3: The question clearly and directly relates to the criterion.

###Feedback:"""


def evaluate_conv_questions_prometheus(dataset, eval_prompt, evaluator_name, quality_threshold=2):
    """
    Mirrors evaluate_conv_questions but uses a Prometheus LM judge.

    Each question extracted from the journalist's utterances is scored individually
    on a 1-3 scale against the criterion in eval_prompt['instruction'].
    A question is considered high-quality if its score >= quality_threshold (default 2).
    The final score per row is len(good_questions) / len(all_questions).
    """
    eval_scores = []
    for row in tqdm(dataset):
        journalist_utters = [x['content'] for x in row['generated_conversation'] if x['role'] == 'assistant']
        all_questions = extract_questions('\n\n'.join(journalist_utters))
        if not all_questions:
            eval_scores.append({'reasons': {'good_questions': [], 'all_questions': []}, 'score': 0})
            continue

        good_questions = []
        for question in all_questions:
            prompt = PROMETHEUS_QUESTION_TEMPLATE.format(
                criterion=eval_prompt['instruction'].strip(),
                question=question,
            )
            try:
                completion = prometheus_eval_client.chat.completions.create(
                    model=evaluator_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=256
                )
                output = completion.choices[0].message.content
                match = re.search(r'\[RESULT\]\s*(\d+)', output)
                if match and int(match.group(1)) >= quality_threshold:
                    good_questions.append((question, output))
            except OpenAIError as e:
                print(f"OpenAI API Error on question '{question}': {e}")
            except Exception as e:
                print(f"Unexpected error on question '{question}': {e}")

        score = float(len(good_questions)) / float(len(all_questions))
        eval_scores.append({'reasons': {'good_questions': good_questions, 'all_questions': all_questions}, 'score': score})

    dataset = dataset.add_column('{}_scoring_parsed'.format(eval_prompt['strategy_name']), eval_scores)
    return dataset


def evaluate_conv_questions_local_prometheus(dataset, eval_prompt, model_name_or_path="prometheus-eval/prometheus-7b-v2.0", quality_threshold=2, batch_size=16):
    """
    Same logic as evaluate_conv_questions_prometheus but loads the model locally
    using HuggingFace transformers instead of calling an API.
    Questions are batched for faster inference.
    """
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # required for correct batch generation
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    criterion = eval_prompt['instruction'].strip()

    # Collect all (row_idx, question) pairs and build prompts
    row_questions = []  # list of (row_idx, question)
    all_questions_per_row = []
    for row_idx, row in enumerate(dataset):
        journalist_utters = [x['content'] for x in row['generated_conversation'] if x['role'] == 'assistant']
        questions = extract_questions('\n\n'.join(journalist_utters))
        all_questions_per_row.append(questions)
        for q in questions:
            row_questions.append((row_idx, q))

    # Build prompts for all questions
    prompts = [
        PROMETHEUS_QUESTION_TEMPLATE.format(criterion=criterion, question=q)
        for _, q in row_questions
    ]
    # Run batched inference
    outputs = []
    for i in tqdm(range(0, len(prompts), batch_size), desc="Batched inference"):
        batch_prompts = prompts[i:i + batch_size]
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
        prompt_lengths = inputs['input_ids'].shape[1]
        try:
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                )
            for j, seq in enumerate(output_ids):
                # Each sequence may have different prompt length due to padding,
                # so decode only newly generated tokens
                input_len = inputs['input_ids'].shape[1]
                outputs.append(tokenizer.decode(seq[input_len:], skip_special_tokens=True))
                # print(prompts[j])
                # print('\n')
                # print(outputs[-1])
        except Exception as e:
            print(f"Unexpected error on batch {i}: {e}")
            outputs.extend([""] * len(batch_prompts))

    # Aggregate results back per row
    good_questions_per_row  = [[] for _ in range(len(dataset))]
    all_questions_reasoning = [[] for _ in range(len(dataset))]
    for (row_idx, question), output in zip(row_questions, outputs):
        match = re.search(r'\[RESULT\]\s*(\d+)', output)
        if match and int(match.group(1)) >= quality_threshold:
            good_questions_per_row[row_idx].append((question, output))
        all_questions_reasoning[row_idx].append(output)


    eval_scores = []
    for row_idx, all_questions in enumerate(all_questions_per_row):
        if not all_questions:
            eval_scores.append({'reasons': {'good_questions': [], 'all_questions': []}, 'score': 0})
        else:
            good_questions = good_questions_per_row[row_idx]
            row_reasoning = all_questions_reasoning[row_idx]
            score = float(len(good_questions)) / float(len(all_questions))
            eval_scores.append({'reasons': {'good_questions': good_questions, 'all_questions': all_questions, 'all_questions_reasoning': row_reasoning}, 'score': score})

    dataset = dataset.add_column('{}_scoring_parsed'.format(eval_prompt['strategy_name']), eval_scores)
    return dataset


def get_llm_avg_scores(llm_eval, prompts_to_eval):
    scoring_matrix = np.array([[item['{}_scoring_parsed'.format(prompt['strategy_name'])]['score'] for prompt in prompts_to_eval if '{}_scoring_parsed'.format(prompt['strategy_name']) in item]
                     for item in llm_eval]).astype(float)
    
    # for k in [0,3,4,5]:
    #     for prompt in prompts_to_eval:
    #         print('clarity:', len(llm_eval[k]['{}_scoring_parsed'.format(prompt['strategy_name'])]['reasons']['all_questions']), 
    #               len(llm_eval[k]['{}_scoring_parsed'.format(prompt['strategy_name'])]['reasons']['good_questions']))
    #     print('=====')
    scoring_matrix[scoring_matrix == None] = 0.00
    avg_scoring = np.mean(scoring_matrix, axis=0).astype(float)
    avg_scoring = np.around(avg_scoring, 2)
    return list(avg_scoring) + [round(hmean(avg_scoring), 2)]


def load_dataset(ds_or_path, split=None):
    """Load a dataset from disk, HuggingFace Hub, or return as-is if already loaded.

    Parameters:
        ds_or_path: A datasets.Dataset, a local disk path (str), or a HuggingFace dataset id (str).
        split: Optional split name (e.g. 'train') when loading from HuggingFace Hub.
    """
    if isinstance(ds_or_path, datasets.Dataset):
        return ds_or_path
    if isinstance(ds_or_path, str):
        if os.path.isdir(ds_or_path):
            return datasets.load_from_disk(ds_or_path)
        else:
            return datasets.load_dataset(ds_or_path, split=split)
    raise ValueError(f"Cannot load dataset from {ds_or_path!r}")


def llm_based_evaluation(prompts_to_eval, datasets_to_eval, force_generation=False, evaluator_name="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", eval_conv_questions=False, hf_split=None, use_prometheus=False):
    """
    Parameters:
        datasets_to_eval: dict mapping name -> (ds_or_path, save_path)
            ds_or_path can be:
              - a datasets.Dataset object
              - a local disk path string (loaded with load_from_disk)
              - a HuggingFace Hub dataset id string (loaded with load_dataset)
        hf_split: split to use when loading from HuggingFace Hub (e.g. 'train').
        use_prometheus: if True and eval_conv_questions is True, use evaluate_conv_questions_prometheus
            (Prometheus LM judge) instead of the default JSON-structured judge.
            Results are saved under ds_journalist_eval_prometheus/ to avoid conflicts.
    """
    llm_eval_results = {}
    for name, ds_nd_path in datasets_to_eval.items():
        ds = load_dataset(ds_nd_path[0], split=hf_split)
        ds_path = ds_nd_path[1]
        if not eval_conv_questions:
            ds_path = ds_path + '/ds_eval/' + evaluator_name.split('/')[0]
        elif use_prometheus:
            ds_path = ds_path + '/ds_journalist_eval_prometheus/' + evaluator_name.split('/')[0]
        else:
            ds_path = ds_path + '/ds_journalist_eval/' + evaluator_name.split('/')[0]
        
        if os.path.exists(ds_path) and not force_generation:
            print('Loading {} from already saved file'.format(ds_path))
            llm_eval_results[name] = datasets.load_from_disk(ds_path)
        else:
            for eval_prompt in prompts_to_eval:
                if eval_conv_questions and use_prometheus:
                    ds = evaluate_conv_questions_local_prometheus(ds, eval_prompt, model_name_or_path=evaluator_name)
                elif eval_conv_questions:
                    ds = evaluate_conv_questions(ds, eval_prompt, evaluator_name=evaluator_name)
                else:
                    ds = evaluate_communicative_quality(ds, eval_prompt, evaluator_name=evaluator_name)
            
            llm_eval_results[name] = ds
            ds.save_to_disk(ds_path)

    # print(tabulate(
    #     [[name] + get_llm_avg_scores(res, prompts_to_eval) for name, res in llm_eval_results.items()],
    #     headers=['#'] + [p['strategy_name'] for p in prompts_to_eval] + ['Avg']
    # ))

    return llm_eval_results