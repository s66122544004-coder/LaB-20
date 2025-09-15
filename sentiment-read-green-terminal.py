#!/usr/bin/env python3
import ollama
from langchain.prompts import PromptTemplate

# ตั้งค่า Prompt
prompt_template = PromptTemplate.from_template(
    """
    [System Instructions]
    You are an AI assistant specialized in evaluating sentiment.
    Your job is to determine whether a given sentence is positive or negative.

    [Sentiment Analysis Guidelines]
    - If the sentence is positive, respond with "green".
    - If the sentence is negative, respond with "red".
    - If the sentiment is unclear, respond with "neutral".

    [User Query]
    - Sentence: {input}

    [Response Format]
    - Only respond with "green", "red", or "neutral".
    """
)

# ฟังก์ชันสำหรับรับข้อความตอบกลับจาก AI แบบสตรีม
def model_response_generator(input_text):
    formatted_prompt = prompt_template.format(input=input_text)

    # ★ เปลี่ยนชื่อโมเดลที่นี่
    stream = ollama.chat(
        model="qwen3:1.7b",      # ← ใช้โมเดล Qwen3 ขนาด 1.7B
        messages=[{"role": "user", "content": formatted_prompt}],
        stream=True,
    )

    full_response = ""
    for chunk in stream:
        full_response += chunk["message"]["content"]
    return full_response

# ประวัติการสนทนา
messages = []

print("ยินดีต้อนรับสู่ระบบสนทนา AI!")
print("พิมพ์ 'exit' เพื่อออกจากโปรแกรม.")

while True:
    user_input = input("\nคุณ: ")

    if user_input.lower() == "exit":
        print("ขอบคุณที่ใช้บริการ!")
        break

    messages.append({"role": "user", "content": user_input})

    print("\nAI: กำลังคิด...")
    full_response = model_response_generator(user_input)

    last_word = str(full_response).split()[-1]
    print("AI (last word):", last_word)

    print("AI (full):", full_response)

    messages.append({"role": "assistant", "content": full_response})
