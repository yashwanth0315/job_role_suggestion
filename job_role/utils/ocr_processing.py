import pytesseract
from PIL import Image
import pdfplumber
import re
import os
import pandas as pd

# ✅ For Windows — set Tesseract path if needed
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# =====================================================
# Step 1 — Extract text (auto-detect PDF or image)
# =====================================================
def extract_text_auto(input_path):
    """
    Extracts text from either a PDF or an image.
    """
    text = ""
    ext = os.path.splitext(input_path)[-1].lower()

    try:
        if ext == ".pdf":
            with pdfplumber.open(input_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text() or ""
                    text += page_text + "\n"

        elif ext in [".png", ".jpg", ".jpeg"]:
            img = Image.open(input_path)
            text = pytesseract.image_to_string(img)

        else:
            raise ValueError("Unsupported file format. Use PDF or Image.")

    except Exception as e:
        print(f"❌ Error extracting text: {e}")
        return ""

    # Clean up spacing and punctuation
    text = text.replace("|", " ").replace(":", " ").replace("\n", " ")
    text = re.sub(r"\s{2,}", " ", text)
    return text


# =====================================================
# Step 2 — Parse subjects from text
# =====================================================
def parse_all_subjects(text):
    """
    Parses all subjects (subject code, name, credits, grade) from extracted text.
    Works with both well-formatted and merged-line PDFs.
    """
    subjects = []

    # Flexible regex to match NITR & Vishnu-style grade cards
    pattern = re.compile(
        r"([A-Z]{2}\d{4})\s+([A-Za-z0-9\-&()\/., ]+?)\s+\d[-–]?\d[-–]?\d?\s+(\d+)\s+(EX|A|B|C|D|P|F)"
    )

    matches = pattern.findall(text)

    # If nothing found, try fallback (no 3-0-0 pattern)
    if not matches:
        pattern = re.compile(
            r"([A-Z]{2}\d{4})\s+([A-Za-z0-9\-&()\/., ]+?)\s+(\d+)\s+(EX|A|B|C|D|P|F)"
        )
        matches = pattern.findall(text)

    for match in matches:
        if len(match) == 4:
            code, subject, credits, grade = match
            subjects.append([code.strip(), subject.strip(), int(credits), grade.strip()])

    df = pd.DataFrame(subjects, columns=["Code", "Subject", "Credits", "Grade"]).drop_duplicates()

    if df.empty:
        print("⚠️ No subjects found — check PDF text extraction formatting.")
    else:
        print(f"✅ Extracted {len(df)} subjects.")

    return df


# =====================================================
# Step 3 — Map grade → numeric point
# =====================================================
def map_grade_points(df):
    grade_to_point = {"EX": 10, "A": 9, "B": 8, "C": 7, "D": 6, "P": 5, "F": 2}
    df["Grade_Point"] = df["Grade"].map(grade_to_point).fillna(0).astype(int)
    return df


# =====================================================
# Step 4 — Role weight mapping (same as training)
# =====================================================
role_weights = {
    "Mathematics": {"Data Scientist": 5, "AI Engineer": 5, "Software Engineer": 3},
    "Data Structures": {"Software Engineer": 5, "AI Engineer": 4, "Data Scientist": 4},
    "Computer Networks": {"Backend Engineer": 5, "DevOps Engineer": 5, "Cybersecurity Engineer": 5},
    "Operating Systems": {"Backend Engineer": 5, "DevOps Engineer": 5, "Cybersecurity Engineer": 5},
    "Database": {"Software Engineer": 4, "Data Scientist": 3, "Backend Engineer": 4},
    "Compiler": {"Backend Engineer": 3, "Software Engineer": 3},
    "Microprocessor": {"Embedded Engineer": 5, "Backend Engineer": 3},
    "Computer Vision": {"AI Engineer": 5, "Data Scientist": 4},
    "NLP": {"AI Engineer": 5, "Data Scientist": 5},
    "Machine Learning": {"AI Engineer": 5, "Data Scientist": 5},
    "Software Engineering": {"Software Engineer": 5, "Backend Engineer": 4, "DevOps Engineer": 4},
    "Distributed Systems": {"DevOps Engineer": 5, "Backend Engineer": 4},
    "Cyber Security": {"Cybersecurity Engineer": 5, "Network Engineer": 4},
    "Cloud Computing": {"DevOps Engineer": 5, "Cloud Engineer": 5},
    "Deep Learning": {"AI Engineer": 5, "Data Scientist": 5},
    "Operating Systems Laboratory": {"Backend Engineer": 3, "DevOps Engineer": 4},
    "Data Communication": {"Network Engineer": 4, "Backend Engineer": 3},
}


# =====================================================
# Step 5 — Compute role scores from subject grades
# =====================================================
def compute_role_scores(df):
    roles = sorted({r for v in role_weights.values() for r in v})
    role_scores = {role: 0 for role in roles}

    for _, row in df.iterrows():
        subject = row["Subject"]
        gp = row["Grade_Point"]
        for key in role_weights:
            if key.lower() in subject.lower():
                for role, weight in role_weights[key].items():
                    role_scores[role] += gp * weight

    # Normalize scores
    max_score = max(role_scores.values()) if role_scores else 1
    for r in role_scores:
        role_scores[r] = round(role_scores[r] / max_score, 3)

    return role_scores


# =====================================================
# Step 6 — Main function (used by Flask)
# =====================================================
def extract_subject_grades(file_path):
    """
    Entry point for Flask app.
    Returns:
        grades_df (DataFrame)
        role_scores (dict)
    """
    try:
        text = extract_text_auto(file_path)
        grades_df = parse_all_subjects(text)

        if grades_df.empty:
            return pd.DataFrame(), {r: 0 for r in role_weights.keys()}

        grades_df = map_grade_points(grades_df)
        role_scores = compute_role_scores(grades_df)

        return grades_df, role_scores

    except Exception as e:
        print("❌ OCR Processing Error:", e)
        return pd.DataFrame(), {}


# =====================================================
# Debug (optional standalone run)
# =====================================================
if __name__ == "__main__":
    test_file = "data/GRADE_CARD.pdf"  # test path
    df, scores = extract_subject_grades(test_file)
    print(df.head())
    print("\nRole Scores:", scores)
