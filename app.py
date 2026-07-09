from fastapi import FastAPI
from pydantic import BaseModel
from textblob import TextBlob
from google import genai
from dotenv import load_dotenv
import os

# Load .env file
load_dotenv()

# Gemini Client
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# FastAPI App
app = FastAPI(title="InspireAI Backend")


# Request Model
class QuoteRequest(BaseModel):
    goal: str
    mood_text: str


# Home API
@app.get("/")
def home():
    return {
        "message": "Welcome to InspireAI Backend"
    }


# Mood Detection
def detect_mood(text):
    polarity = TextBlob(text).sentiment.polarity

    if polarity > 0.5:
        return "Happy"
    elif polarity > 0:
        return "Positive"
    elif polarity < -0.5:
        return "Sad"
    else:
        return "Neutral"


# Generate Quote API
@app.post("/generate")
def generate_quote(data: QuoteRequest):

    mood = detect_mood(data.mood_text)

    prompt = f"""
You are an AI motivational coach.

Goal:
{data.goal}

Detected Mood:
{mood}

Generate ONE unique motivational quote.

Keep it under 30 words.
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return {
        "goal": data.goal,
        "mood": mood,
        "quote": response.text
    }