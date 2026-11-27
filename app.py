from flask import Flask, render_template_string, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

app = Flask(__name__)

# Step 1: Labeled training dataset (ethically sourced sample check-in statements)
training_texts = [
    # Low Stress / Balanced
    "I finished my physics notes and feel confident about tomorrow's test",
    "Had a good study session today and took proper breaks",
    "Feeling calm, organized, and ready for class",
    "Completed my homework early and slept well",
    "I understand the chapter concepts clearly and feel relaxed",
    # Moderate Stress / Needs Pacing
    "I have a lot of syllabus left to revise before next week",
    "Feeling a bit pressured with assignments and lab records",
    "Tired after school and worried about managing my study schedule",
    "Struggling a little with one topic but still catching up",
    "Slightly anxious about upcoming exams and time management",
    # High Stress / Burnout Risk
    "I feel completely overwhelmed and cannot focus on anything",
    "Exhausted, stressed out, and falling behind on every subject",
    "Panicking about exams and haven't been sleeping properly",
    "Too much pressure and feeling burnt out from studying all day",
    "I feel stuck, anxious, and unable to keep up with expectations",
]

training_labels = [
    "Balanced & Focused",
    "Balanced & Focused",
    "Balanced & Focused",
    "Balanced & Focused",
    "Balanced & Focused",
    "Moderate Pressure",
    "Moderate Pressure",
    "Moderate Pressure",
    "Moderate Pressure",
    "Moderate Pressure",
    "High Stress Alert",
    "High Stress Alert",
    "High Stress Alert",
    "High Stress Alert",
    "High Stress Alert",
]

guidance_map = {
    "Balanced & Focused": (
        "You're in a steady rhythm. Keep a 45/10 study-break cycle and do a quick "
        "active-recall summary of what you learned today."
    ),
    "Moderate Pressure": (
        "Break your pending tasks into two small priorities for today. Try a 25-minute "
        "Pomodoro sprint and step away from screens afterward."
    ),
    "High Stress Alert": (
        "Pause intensive studying for now. Drink water, take a 10–15 minute walk or deep "
        "breathing break, and consider talking with a teacher, parent, or counselor."
    ),
}

# Step 2: Train ML pipeline
model = make_pipeline(TfidfVectorizer(lowercase=True, stop_words="english"), LogisticRegression(max_iter=500))
model.fit(training_texts, training_labels)

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MindCheck AI — Student Well-Being Prototype</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 680px; margin: 40px auto; padding: 0 20px; background: #f6f8fb; color: #1f2937; }
    .card { background: #fff; padding: 24px; border-radius: 12px; box-shadow: 0 4px 14px rgba(0,0,0,0.06); }
    textarea { width: 100%; height: 100px; padding: 12px; border-radius: 8px; border: 1px solid #cbd5e1; font-size: 15px; box-sizing: border-box; }
    button { margin-top: 12px; padding: 10px 20px; background: #2563eb; color: #fff; border: none; border-radius: 8px; font-size: 15px; cursor: pointer; }
    button:hover { background: #1d4ed8; }
    .result { margin-top: 20px; padding: 16px; border-radius: 8px; background: #eff6ff; border-left: 4px solid #2563eb; }
    .meta { color: #475569; font-size: 14px; margin-top: 6px; }
  </style>
</head>
<body>
  <div class="card">
    <h2>MindCheck AI (SDG 3 &amp; SDG 4 Prototype)</h2>
    <p>Enter how you're feeling about your studies or routine today to test the prototype:</p>
    <form method="POST">
      <textarea name="checkin" placeholder="Example: I have two tests this week and feel a bit overwhelmed..." required>{{ user_input or "" }}</textarea>
      <button type="submit">Analyze Check-In</button>
    </form>

    {% if prediction %}
    <div class="result">
      <strong>Predicted State:</strong> {{ prediction }}
      <div class="meta"><strong>Model Confidence:</strong> {{ confidence }}%</div>
      <p style="margin-top: 10px;"><strong>Suggested Next Step:</strong> {{ advice }}</p>
    </div>
    {% endif %}
  </div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    advice = None
    user_input = ""

    if request.method == "POST":
        user_input = request.form.get("checkin", "").strip()
        if user_input:
            prediction = model.predict([user_input])[0]
            probs = model.predict_proba([user_input])[0]
            confidence = round(max(probs) * 100, 1)
            advice = guidance_map.get(prediction, "Take a short break and review your goals.")

    return render_template_string(
        HTML_PAGE,
        prediction=prediction,
        confidence=confidence,
        advice=advice,
        user_input=user_input,
    )

if __name__ == "__main__":
    app.run(debug=True)