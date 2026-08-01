# gemini_helper.py
# Same File Name, Groq Inside

import os
from groq import Groq

# -----------------------------------
# Add Your Groq API Key
# -----------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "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")
client = Groq(api_key=GROQ_API_KEY)

MODEL_NAME = "llama-3.1-8b-instant"


# -----------------------------------
# Suggest Best Columns
# -----------------------------------
def suggest_columns(columns):

    try:

        prompt = f"""
You are a data analyst.

Dataset columns:
{columns}

Suggest 5 useful sales prediction column combinations.

Rules:
- Use bullet points
- Prefer Sales / Revenue / Profit as target
- Keep short
"""

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.5
        )

        return response.choices[0].message.content

    except Exception as e:

        return f"AI Suggestion Error: {e}"


# -----------------------------------
# Explain Prediction Result
# -----------------------------------
def explain_result(model_name, x_col, y_col, pred, score):

    try:

        prompt = f"""
You are an expert business consultant.

Prediction Result:

Model: {model_name}
Input: {x_col}
Target: {y_col}
Predicted Value: {pred}
Accuracy Score: {score}

Give exactly 8 practical business insights.

Examples:
- Increase burger stock in evenings
- Hire more staff in December
- Run discounts in weak months
- Promote combos on weekends

Rules:
- Bullet points only
- No headings
- Short and useful
"""

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.7
        )

        return response.choices[0].message.content

    except Exception as e:

        return f"AI Insight Error: {e}"