"""Course template inference and length handling. No training data imports."""
import re

import torch
from transformers import GenerationConfig

SYSTEM_PROMPT = '질문에 한국어로 답하세요. 답변은 1~2문장, 공백으로 구분한 30어절 이내로 작성하세요. 핵심 내용만 포함하세요.'

def limit_answer(text):
    # 완성 문장을 우선 보존한다. 첫 문장 자체가 길면 30어절에서 자른다.
    text = ' '.join(text.split())
    text = re.sub(r'([.!?。！？]+)(?=[^0-9.!?。！？\s])', r'\1 ', text)
    if not text:
        return ''
    parts = re.split(r'(?<=[.!?。！？])\s+|(?<=다\.)(?=[가-힣A-Za-z])', text)
    out = []
    for part in parts[:2]:
        if len((' '.join(out+[part])).split())>30:
            break
        out.append(part)
    if not out:
        return ' '.join(text.split()[:30]).rstrip('.,!?')+'.'
    if len(out)==2 and not out[-1].endswith(('.', '?', '!', '。','！','？')):
        out.pop()
    return ' '.join(out).strip()

MAX_NEW_TOKENS = 128
BATCH_SIZE = 4

@torch.inference_mode()
def answer_questions(model, tokenizer, questions, *, raw=False):
    if not isinstance(questions, list) or not questions or any(
        not isinstance(question, str) or not question.strip() for question in questions
    ):
        raise ValueError("QUESTIONS에 비어 있지 않은 질문 문자열을 한 개 이상 넣으세요.")
    config = GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS, use_cache=True,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    device = model.get_input_embeddings().weight.device
    answers = []
    for start in range(0, len(questions), BATCH_SIZE):
        messages = [
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": question.strip()}]
            for question in questions[start:start + BATCH_SIZE]
        ]
        batch = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, padding=True,
            return_tensors="pt", return_dict=True,
        ).to(device)
        result = model.generate(**batch, generation_config=config)
        answer_ids = result[:, batch.input_ids.shape[1]:]
        answers.extend((answer.strip() if raw else limit_answer(answer)) for answer in tokenizer.batch_decode(
            answer_ids, skip_special_tokens=True,
        ))
    return answers
