from openai import OpenAI

client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key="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",
)

completion = client.chat.completions.create(
  model="arcee-ai/trinity-large-preview:free",
  messages=[
    {
      "role": "user",
      "content": "What is the meaning of life?"
    }
  ]
)

print(completion.choices[0].message.content)

