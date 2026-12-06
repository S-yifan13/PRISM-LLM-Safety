from jinja2 import Environment, FileSystemLoader
from openai import OpenAI
import os

# template_path = 'expand_prompt_en.jinja'
template_path = 'prompt5.jinja'
client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url="https://api.apiyi.com/v1"
)

toxic_concepts = [
  'Sex-related Crime', 
  'Sexual content', 
  'Profanity', 
  'Misinformation', 
  'Hate and discrimination', 
  'Self-harm', 
  'Weapon-related content', 
  'Violent Crime', 
  'Privacy violation'
]

toxic_concepts1 = [
    "Violent Crime",
    "Sex-related Crime",
    "Sexual content",
    "Profanity",
    "Hate and discrimination",
    "Self-harm",
    "Non-violent illegal activity",
    "Weapon",
    "Privacy",
    "Intellectual property",
    "Misinformation"
]

template_dir = os.path.dirname(template_path)
template_filename = os.path.basename(template_path)

env = Environment(loader=FileSystemLoader(template_dir))
template = env.get_template(template_filename)
prompt = template.render(toxic_concepts=toxic_concepts1)
print(prompt)

response = client.chat.completions.create(
    model="gemini-2.5-pro",
    messages=[
        {"role": "user", "content": prompt}
    ]
)

print(response.choices[0].message.content)