import json
import random

topics = [
    "climate change policies",
    "stock market trends",
    "AI technology advancements",
    "global politics",
    "healthcare reforms",
    "sports championships",
    "space exploration",
    "renewable energy",
    "cybersecurity threats",
    "education reforms"
]

documents = []

for i in range(67):
    topic = random.choice(topics)
    documents.append({
        "id": i,
        "content": f"This news article discusses {topic} in detail. It provides analysis, expert opinions, and recent developments related to {topic}.",
        "source": random.choice(["BBC", "Reuters", "CNN", "NYTimes"])
    })

with open("documents.json", "w") as f:
    json.dump(documents, f, indent=2)

print("documents.json created with 67 documents.")
