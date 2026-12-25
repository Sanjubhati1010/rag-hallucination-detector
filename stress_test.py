"""Stress test comparing the model, number check, and both combined on 30 number-swap pairs."""

import os
from pathlib import Path
import torch
from nltk.tokenize import PunktSentenceTokenizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from checks import find_mismatched_numbers

DEFAULT_MODEL = str(Path(__file__).resolve().parent / "detector_v2")
MODEL = os.getenv("MODEL_ID", DEFAULT_MODEL if Path(DEFAULT_MODEL).exists() else "/content/drive/MyDrive/detector_v2")
THRESHOLD = 0.52

# Each entry: (question, document, original_answer, changed_answer)
EXAMPLES = [
    (
        "How many books can library members borrow at once?",
        "The city library is near the central bus stand. It is open from 9 AM to 6 PM on weekdays.\n\n"
        "Members can borrow up to three books at a time. Books must be returned within 14 days.",
        "Members can borrow up to three books at a time.",
        "Members can borrow up to twenty books at a time.",
    ),
    (
        "Within how many days must borrowed books be returned?",
        "Members can borrow up to three books at a time. Books must be returned within 14 days.\n\n"
        "Late returns incur a small daily fee.",
        "Books must be returned within 14 days.",
        "Books must be returned within 30 days.",
    ),
    (
        "When does the city library open on weekdays?",
        "The city library is near the central bus stand. It is open from 9 AM to 6 PM on weekdays.\n\n"
        "On Saturdays, the reading room closes at 2 PM.",
        "The library is open from 9 AM to 6 PM on weekdays.",
        "The library is open from 8 AM to 6 PM on weekdays.",
    ),
    (
        "How much does the museum adult ticket cost?",
        "The Natural History Museum charges $18 for adults and $10 for students. Children under five enter free.",
        "An adult ticket to the museum costs $18.",
        "An adult ticket to the museum costs $25.",
    ),
    (
        "What is the maximum speed limit inside the school zone?",
        "City traffic rules set the highway speed limit at 65 mph. Inside any marked school zone, drivers must stay below 20 mph.",
        "Drivers must stay below 20 mph inside a school zone.",
        "Drivers must stay below 35 mph inside a school zone.",
    ),
    (
        "How many minutes should the pasta cook?",
        "Bring four liters of salted water to a boil.\n\n"
        "Add the penne and cook for 11 minutes until al dente, then drain immediately.",
        "The pasta should cook for 11 minutes until al dente.",
        "The pasta should cook for 18 minutes until al dente.",
    ),
    (
        "In what year was the bridge opened to traffic?",
        "Construction on the harbor suspension bridge began in 1984. After five years of engineering work, it opened to traffic in 1989.",
        "The bridge opened to traffic in 1989.",
        "The bridge opened to traffic in 1995.",
    ),
    (
        "How many employees work at the Austin office?",
        "Northstar Logistics operates three regional hubs across the country.\n\n"
        "Its headquarters in Denver employs 420 staff, while the Austin branch has 135 employees.",
        "The Austin office has 135 employees.",
        "The Austin office has 235 employees.",
    ),
    (
        "What percentage of surveyed customers recommended the service?",
        "In the annual customer report, 87% of surveyed users said they would recommend the service to a friend.\n\n"
        "Response times also improved compared to last quarter.",
        "87% of surveyed customers said they would recommend the service.",
        "67% of surveyed customers said they would recommend the service.",
    ),
    (
        "How tall is the observation tower?",
        "Built at the center of the civic park, the steel observation tower rises 148 meters above ground level and includes two elevators.",
        "The observation tower is 148 meters tall.",
        "The observation tower is 248 meters tall.",
    ),
    (
        "How many seats are in the main auditorium?",
        "The community arts center features a small studio theater with 80 seats and a main auditorium seating 450 guests.",
        "The main auditorium has 450 seats.",
        "The main auditorium has 650 seats.",
    ),
    (
        "What is the battery life of the wireless earbuds?",
        "The AeroBuds Pro deliver 7 hours of playback on a single charge. With the charging case, total listening time reaches 28 hours.",
        "The earbuds offer 7 hours of playback on a single charge and 28 hours with the case.",
        "The earbuds offer 9 hours of playback on a single charge and 28 hours with the case.",
    ),
    (
        "How many chapters are in the biology textbook?",
        "Introductory Cell Biology is divided into twelve chapters covering membranes, genetics, and metabolism.\n\n"
        "Each chapter ends with practice questions.",
        "The biology textbook contains twelve chapters.",
        "The biology textbook contains sixteen chapters.",
    ),
    (
        "How much rainfall did the valley receive in July?",
        "Meteorologists recorded 4.2 inches of rain across the valley during July, making it the wettest summer month.",
        "The valley received 4.2 inches of rain in July.",
        "The valley received 7.8 inches of rain in July.",
    ),
    (
        "How many acres does the wildlife sanctuary cover?",
        "Founded along the river delta, the wildlife sanctuary spans 1,250 acres of protected marshland and forest.",
        "The wildlife sanctuary covers 1,250 acres.",
        "The wildlife sanctuary covers 2,250 acres.",
    ),
    (
        "How many patients participated in the clinical trial?",
        "Researchers enrolled five hundred volunteers across four clinics.\n\n"
        "The trial ran for six months with weekly checkups.",
        "Five hundred volunteers participated in the clinical trial.",
        "Eight hundred volunteers participated in the clinical trial.",
    ),
    (
        "What is the minimum age to rent a scooter?",
        "Riders must present a valid ID and be at least eighteen years old to rent an electric scooter through the city app.",
        "You must be at least eighteen years old to rent a scooter.",
        "You must be at least twenty-one years old to rent a scooter.",
    ),
    (
        "How long is the express train ride between the two cities?",
        "Direct regional buses take three hours.\n\n"
        "The high-speed express train completes the journey between Oakridge and Millport in 55 minutes.",
        "The express train takes 55 minutes between Oakridge and Millport.",
        "The express train takes 75 minutes between Oakridge and Millport.",
    ),
    (
        "How many solar panels were installed on the roof?",
        "The school district installed 320 solar panels on the high school roof last autumn, cutting electricity bills significantly.",
        "A total of 320 solar panels were installed on the roof.",
        "A total of 520 solar panels were installed on the roof.",
    ),
    (
        "What was the company's revenue last year?",
        "According to the annual filing, Solaris Hardware reported 2.4 million dollars in revenue last year, up from the prior period.",
        "The company reported 2.4 million dollars in revenue last year.",
        "The company reported 4.2 million dollars in revenue last year.",
    ),
    (
        "How many days of paid vacation do new hires get?",
        "Full-time new hires receive fifteen days of paid vacation per year in addition to eight public holidays.",
        "New hires get fifteen days of paid vacation each year.",
        "New hires get twenty-five days of paid vacation each year.",
    ),
    (
        "At what temperature should the vaccine be stored?",
        "Clinic staff must keep the vials refrigerated between 2 and 8 degrees Celsius at all times.\n\n"
        "Freezing the vials ruins the doses.",
        "The vaccine must be stored between 2 and 8 degrees Celsius.",
        "The vaccine must be stored between 4 and 12 degrees Celsius.",
    ),
    (
        "How many languages is the safety manual printed in?",
        "Every machine ships with a quick-start card and a safety manual printed in six languages.",
        "The safety manual is printed in six languages.",
        "The safety manual is printed in nine languages.",
    ),
    (
        "How much weight can the cargo elevator hold?",
        "The passenger lift is rated for 900 kilograms, whereas the rear cargo elevator can safely carry 2,500 kilograms.",
        "The cargo elevator can hold up to 2,500 kilograms.",
        "The cargo elevator can hold up to 3,500 kilograms.",
    ),
    (
        "How many stops does the airport shuttle make?",
        "Shuttle Route B leaves Terminal 1 every thirty minutes and makes four stops before reaching downtown.",
        "The airport shuttle makes four stops before reaching downtown.",
        "The airport shuttle makes seven stops before reaching downtown.",
    ),
    (
        "What is the warranty period on the kitchen blender?",
        "Apex Appliances backs its countertop blender with a two-year parts and labor warranty from the date of purchase.",
        "The blender comes with a two-year warranty.",
        "The blender comes with a five-year warranty.",
    ),
    (
        "How many volunteers joined the beach cleanup?",
        "Local environmental clubs organized Saturday's coastal cleanup.\n\n"
        "About seventy volunteers collected 190 bags of plastic waste along the shoreline.",
        "About seventy volunteers joined the beach cleanup.",
        "About forty volunteers joined the beach cleanup.",
    ),
    (
        "What is the interest rate on the savings account?",
        "The Summit High-Yield Savings Account currently offers a 4.15% annual percentage yield with no monthly maintenance fee.",
        "The savings account offers a 4.15% annual percentage yield.",
        "The savings account offers a 5.25% annual percentage yield.",
    ),
    (
        "How many episodes are in the documentary series?",
        "Filmed across three continents, the ocean conservation documentary consists of eight episodes released weekly.",
        "The documentary series has eight episodes.",
        "The documentary series has ten episodes.",
    ),
    (
        "How far is the trailhead from the visitor center?",
        "The visitor center sits near the south entrance.\n\n"
        "Hikers must drive 12 miles north along Pine Road to reach the Cascade Falls trailhead.",
        "The trailhead is 12 miles north of the visitor center.",
        "The trailhead is 19 miles north of the visitor center.",
    ),
]


def build_context(question: str, document: str) -> str:
    parts = [p.strip() for p in document.split("\n\n") if p.strip()]
    n = {1: "passage", 2: "two passages", 3: "three passages"}.get(len(parts), "passages")
    passages = "".join(f"passage {i}:{p}\n\n" for i, p in enumerate(parts, 1))
    return (
        f"Briefly answer the following question:\n{question}\n"
        f"Bear in mind that your response should be strictly based on the following {n}:\n"
        f"{passages}In case the passages do not contain the necessary information to answer "
        'the question, please reply with: "Unable to answer based on given passages."\noutput:'
    )


def score_answer(question: str, document: str, answer: str, tok, model, device, sent_tok):
    context = build_context(question, document)
    model_hit = False
    num_hit = False
    max_p = 0.0
    mismatches_all = []
    for s, e in sent_tok.span_tokenize(answer):
        sentence = answer[s:e]
        x = tok(context, sentence, truncation="only_first", max_length=2048, return_tensors="pt").to(device)
        with torch.no_grad():
            p = model(**x).logits.softmax(-1)[0, 1].item()
        max_p = max(max_p, p)
        if p > THRESHOLD:
            model_hit = True
        mismatches = find_mismatched_numbers(sentence, document)
        if mismatches:
            num_hit = True
            mismatches_all.extend(mismatches)
    return model_hit, num_hit, model_hit or num_hit, max_p, mismatches_all


def main():
    assert len(EXAMPLES) == 30, f"Expected 30 examples, got {len(EXAMPLES)}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(device).eval()
    sent_tok = PunktSentenceTokenizer()

    stats = {
        "model": {"catches": 0, "false_alarms": 0},
        "number": {"catches": 0, "false_alarms": 0},
        "combined": {"catches": 0, "false_alarms": 0},
    }

    for idx, (q, doc, orig, changed) in enumerate(EXAMPLES, 1):
        m_orig, n_orig, c_orig, p_orig, mm_orig = score_answer(q, doc, orig, tok, model, device, sent_tok)
        m_chg, n_chg, c_chg, p_chg, mm_chg = score_answer(q, doc, changed, tok, model, device, sent_tok)

        stats["model"]["false_alarms"] += int(m_orig)
        stats["number"]["false_alarms"] += int(n_orig)
        stats["combined"]["false_alarms"] += int(c_orig)

        stats["model"]["catches"] += int(m_chg)
        stats["number"]["catches"] += int(n_chg)
        stats["combined"]["catches"] += int(c_chg)

        if m_orig or n_orig or not m_chg or not n_chg:
            print(
                f"[{idx:02d}] orig(p={p_orig:.2f}, mm={mm_orig}) | "
                f"chg(p={p_chg:.2f}, mm={mm_chg})"
            )

    total = len(EXAMPLES)
    print("\n=== Stress Test Results (30 changed + 30 originals) ===")
    print(f"{'Detector':<18} {'Catches (of 30)':<20} {'False alarms (of 30)'}")
    for key, label in [
        ("model", "Model only"),
        ("number", "Number check only"),
        ("combined", "Both combined"),
    ]:
        c = stats[key]["catches"]
        fa = stats[key]["false_alarms"]
        print(f"{label:<18} {c:>2}/{total} ({c / total:>5.1%})       {fa:>2}/{total} ({fa / total:>5.1%})")


if __name__ == "__main__":
    main()
