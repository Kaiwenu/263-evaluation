from openai import OpenAI
client = OpenAI()

for m in client.models.list().data:
    print(m.id)