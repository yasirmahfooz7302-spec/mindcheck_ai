# MindCheck AI — Student Well-Being Check-In Prototype

A lightweight, zero-dependency supervised text classification web application built for the **CBSE Artificial Intelligence Curriculum (Subject Code 843)** aligned with **UN SDG 3 (Good Health and Well-Being)** and **SDG 4 (Quality Education)**.

**Source Code:** [app.py](https://github.com/yasirmahfooz7302-spec/mindcheck_ai-1/blob/main/app.py)

---

## Problem Statement
Students preparing for exams often experience unrecognized academic stress before it affects their learning and health. **MindCheck AI** provides a simple, privacy-friendly self-check-in tool that classifies short student reflections into three actionable well-being states and offers immediate study-balance guidance.

## How It Works
- **Algorithm:** Custom **Multinomial Naive Bayes** text classifier with Laplace smoothing implemented from scratch in Python.
- **Zero External Libraries:** Uses only Python's built-in standard library (`http.server`, `threading`, `re`, `math`, `collections`, `html`, `urllib.parse`) so it runs smoothly on mobile and desktop environments alike (including Pydroid 3 on Android tablets).
- **Classification Categories:**
  1. **Balanced & Focused** — Steady study rhythm and positive confidence.
  2. **Moderate Pressure** — Early signs of syllabus or deadline overload.
  3. **High Stress Alert** — Acute overwhelm or burnout requiring immediate rest and support.

## How to Run Locally
1. Clone or download this repository:
   ```bash
   git clone [https://github.com/yasirmahfooz7302-spec/mindcheck_ai-1.git](https://github.com/yasirmahfooz7302-spec/mindcheck_ai-1.git)
   cd mindcheck_ai-1
