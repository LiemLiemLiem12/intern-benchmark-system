"""
Multimodal Dataset Cleaning & Conditional Pairing Pipeline
Project: BENCHMARK-CANDIDATE (End-of-Internship Candidate Evaluation - KLTN)

Implements the 6 Approved Pairing Criteria documented in DECISION_HISTORY.md:
  1. Split Preservation (archive/train_set.csv -> train, validation_set.csv -> val, test_set.csv -> test)
  2. Text Cleaning: UTF-8 mojibake fix, off-domain MTurk sports/classroom removal,
     9-box label-leakage scrubbing, and person_name anonymization -> [INTERN]
  3. Performance Axis Pairing (performance_class 0,1,2 <-> intern_dataset_realistic.csv)
  4. Potential Axis Pairing (potential_class 0,1,2 <-> Extended_Employee...csv & WA_Fn-UseC...csv)
  5. Semantic Aspect & 9-Department Context Matching
  6. Controlled Discrepancy (~80% Consistent, ~10% Leniency Bias, ~5% Strict Rater Bias,
     ~5% Late Bloomer) & 3-Class Target Assignment (End_No_Offer, Extend_Internship, Convert_Fulltime)
"""

from __future__ import annotations

import csv
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "datasets" / "raw"
PROCESSED_DIR = BASE_DIR / "datasets" / "processed"

SEED = 42
ANNUAL_WEEKS = 52.0
ANNUAL_WORK_DAYS = 260.0

ALL_DEPARTMENTS = [
    "IT",
    "Engineering",
    "Finance",
    "Marketing",
    "Sales",
    "HR",
    "Operations",
    "Customer Support",
    "Legal",
]

# ---------------------------------------------------------------------------
# Criterion 2: Text Cleaning, Off-domain Filtering, De-leaking & Anonymization
# ---------------------------------------------------------------------------

MOJIBAKE_MAP = {
    "Ã¢â‚¬â„¢": "'",
    "â€™": "'",
    "â€˜": "'",
    "â€œ": '"',
    "â€\x9d": '"',
    "â€": '"',
    "â€“": "-",
    "â€”": "-",
    "Ã©": "e",
    "\u00a0": " ",
}

# Off-domain crowdworker noise (sports games / classroom school grades)
OFF_DOMAIN_PATTERNS = [
    re.compile(r"\b(opposing players|easy buckets|defensive end|defense end)\b", re.I),
    re.compile(r"\b(passing him the puck|saw the ice|two goals.*team captain)\b", re.I),
    re.compile(r"\b(complaints from the teachers|passes his subjects)\b", re.I),
    re.compile(r"\b(campus interview held at the college|while he was studying in college)\b", re.I),
    re.compile(r"\b(representative of the national science fair)\b", re.I),
]

# Explicit 9-box label-leakage patterns inside feedback text
LEAK_SENTENCE_RE = re.compile(
    r"[^.!?]*\b(classify|categorize|classified|categorized)\b[^.!?]*\b(category|classification|\d)\b[^.!?]*[.!?]?",
    re.I,
)
LEAK_INLINE_PATTERNS = [
    (re.compile(r"\bcategory\s*[1-9]\b", re.I), "solid"),
    (re.compile(r"\bclassification\s*[1-9]\b", re.I), "high"),
    (re.compile(r"\b9\s*[\"']?star[\"']?\b", re.I), "top"),
    (re.compile(r"\b9[-\s]?box\b", re.I), "evaluation"),
]


def fix_encoding(text: str) -> str:
    for bad, good in MOJIBAKE_MAP.items():
        text = text.replace(bad, good)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_off_domain(text: str) -> str | None:
    for pat in OFF_DOMAIN_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(0)
    return None


def scrub_label_leakage(text: str) -> tuple[str, bool]:
    orig = text
    cleaned = LEAK_SENTENCE_RE.sub(" ", text)
    # If removing a whole sentence made text too short (< 60 chars), fallback to inline replacement
    if len(cleaned.strip()) < 60:
        cleaned = text
    for pat, repl in LEAK_INLINE_PATTERNS:
        cleaned = pat.sub(repl, cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, (cleaned != orig)


def _within_edit_distance_1(a: str, b: str) -> bool:
    a, b = a.lower(), b.lower()
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    # Adjacent transposition (e.g. Micheal vs Michael)
    if len(a) == len(b):
        diffs = [i for i in range(len(a)) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1 and a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]]:
            return True
        return False
    # Insertion / deletion of 1 char (e.g. Fischer vs Fisher, Aydin vs Adin, Terrell vs Terell)
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    i = j = diffs = 0
    while i < len(short) and j < len(long_):
        if short[i] == long_[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            j += 1
            if diffs > 1:
                return False
    return True


COMMON_WORDS_DO_NOT_FUZZY = {
    "work", "good", "well", "team", "time", "high", "low", "very", "much", "more",
    "most", "some", "many", "also", "only", "just", "even", "been", "have", "that",
    "this", "with", "from", "they", "them", "will", "able", "need", "needs", "does",
    "done", "make", "made", "take", "took", "hard", "fast", "slow", "late", "star",
    "core", "risk", "role", "goal", "task", "gray", "grey", "rose", "wood", "king",
    "hill", "west", "long", "best", "fine", "fair", "real", "true", "pure", "sure",
}


def anonymize_person_name(text: str, person_name: str) -> str:
    name = (person_name or "").strip()
    if not name:
        return text
    parts = [p for p in re.split(r"\s+", name) if len(p) >= 2]
    if parts:
        last = re.escape(parts[-1])
        first = re.escape(parts[0])
        full = r"\s+".join(re.escape(p) for p in parts)
        patterns = [
            rf"\b(?:Mr|Mrs|Ms|Miss)\.?\s+{full}",
            rf"\b(?:Mr|Mrs|Ms|Miss)\.?\s+{last}",
            rf"\b(?:Mr|Mrs|Ms|Miss)\.?\s+{first}",
            rf"\b{full}",
        ]
        for p in parts:
            if len(p) >= 3:
                patterns.append(rf"\b{re.escape(p)}")
        for pat in patterns:
            text = re.sub(pat + r"(?='s\b|\b)", "[INTERN]", text, flags=re.I)

        # Catch 1-edit-distance MTurk spelling typos of first/last name (e.g. Fischer->fisher, Georgia->Gerogia)
        def _replace_fuzzy_token(match: re.Match[str]) -> str:
            tok = match.group(0)
            if tok.lower() in COMMON_WORDS_DO_NOT_FUZZY:
                return tok
            for p in parts:
                if len(p) >= 5 and _within_edit_distance_1(tok, p):
                    return "[INTERN]"
            return tok

        text = re.sub(r"\b[A-Za-z]{4,}\b", _replace_fuzzy_token, text)
        text = re.sub(r"\b(?:Mr|Mrs|Ms|Miss)\.?\s+\[INTERN\]", "[INTERN]", text, flags=re.I)

    # Collapse consecutive [INTERN] tokens
    text = re.sub(r"(\[INTERN\]\s+)+\[INTERN\]", "[INTERN]", text)
    return text


# ---------------------------------------------------------------------------
# Criterion 5: Semantic Aspect & Department Context Detection
# ---------------------------------------------------------------------------

DEPT_RULES: list[tuple[re.Pattern[str], list[str]]] = [
    (
        re.compile(
            r"\b(coding|programming|software|production bugs?|bugs?\b|ci/cd|cybersecurity|"
            r"electronic security|data visualization|data science|automation|"
            r"technical blockers|migration project|cart page|optimal solutions)\b",
            re.I,
        ),
        ["IT", "Engineering"],
    ),
    (
        re.compile(
            r"\b(sales targets?|closing deals?|close deals?|close deal|promoting products|"
            r"sales team|sales group|marketing|brand)\b",
            re.I,
        ),
        ["Sales", "Marketing"],
    ),
    (
        re.compile(
            r"\b(customer service|customer satisfaction surveys?|phone calls|"
            r"service level agreement|leaderboard)\b",
            re.I,
        ),
        ["Customer Support", "Sales"],
    ),
    (
        re.compile(r"\b(human resources|hiring on new employees|recruiting)\b", re.I),
        ["HR"],
    ),
    (
        re.compile(
            r"\b(attorney|legal|security audit|audit|compliance|computational errors|"
            r"quantitative skills|accounting|budget)\b",
            re.I,
        ),
        ["Legal", "Finance"],
    ),
    (
        re.compile(
            r"\b(manufacturing|machines|equipment|in the lab|wound product|operations)\b",
            re.I,
        ),
        ["Operations", "Engineering"],
    ),
]

RE_ATTENDANCE_ISSUE = re.compile(
    r"\b(late for work|continuously late|arrives late|always late|frequently late|"
    r"showing up on time|shows? up late|hard time showing up|unplanned leaves|"
    r"calls? out|phones? in sick|sick call outs|leaves? early|overstaying .* lunch|"
    r"missed .* meetings|if he even shows up)\b",
    re.I,
)
RE_DEADLINE_ISSUE = re.compile(
    r"\b(missed .* deadlines?|misses deadlines|blew past .* deadline|three weeks late|"
    r"delivered late|slippage|behind on projects|unable to deliver within|"
    r"struggles with accomplishing them on time|lack of speed|works slowly)\b",
    re.I,
)
RE_PUNCTUAL_POSITIVE = re.compile(
    r"\b(always on time|on time with|completed on time|completes .* on time|"
    r"punctual|punctuality is there|before the deadlines?|within the stated deadline|"
    r"timely manner|timely fashion|faster workers)\b",
    re.I,
)
RE_TEAMWORK_PRAISE = re.compile(
    r"\b(team player|joy to work with|collaborative|colloborative|helpful to others|"
    r"helps interns|glue that keeps the team|gets along great|gets along with everyone|"
    r"loved by all|supportive coworker|works well with others|friendly, approachable)\b",
    re.I,
)
RE_TEAMWORK_ISSUE = re.compile(
    r"\b(not a team\s?player|conflicts with .* colleagues|difficult to work with|"
    r"hard time interacting|argues with|disrespectful to .* coworkers|arrogant|"
    r"trouble sharing .* knowledge|combative|does not work well in a team|"
    r"does not work well with (the team|others))\b",
    re.I,
)


def detect_text_signals(text: str) -> dict:
    matched_depts: list[str] = []
    for pat, depts in DEPT_RULES:
        if pat.search(text):
            for d in depts:
                if d not in matched_depts:
                    matched_depts.append(d)
    return {
        "candidate_depts": matched_depts if matched_depts else ALL_DEPARTMENTS,
        "is_domain_specific": bool(matched_depts),
        "attendance_issue": bool(RE_ATTENDANCE_ISSUE.search(text)),
        "deadline_issue": bool(RE_DEADLINE_ISSUE.search(text)),
        "punctual_positive": bool(RE_PUNCTUAL_POSITIVE.search(text)),
        "teamwork_praise": bool(RE_TEAMWORK_PRAISE.search(text)),
        "teamwork_issue": bool(RE_TEAMWORK_ISSUE.search(text)),
    }


# ---------------------------------------------------------------------------
# Data Loading & Tabular Pool Preparation (Criteria 3 & 4)
# ---------------------------------------------------------------------------


def load_intern_pool() -> list[dict]:
    path = RAW_DIR / "intern_dataset_realistic.csv"
    with path.open("r", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))

    # Compute medians by Performance_Score quartile for clean imputation of ~3.9% missing fields
    complete_ct = [float(r["Completion_Time"]) for r in raw_rows if r["Completion_Time"] != ""]
    complete_fr = [float(r["Feedback_Rating"]) for r in raw_rows if r["Feedback_Rating"] != ""]
    complete_at = [float(r["Attendance"]) for r in raw_rows if r["Attendance"] != ""]
    med_ct = statistics.median(complete_ct)
    med_fr = statistics.median(complete_fr)
    med_at = statistics.median(complete_at)

    cleaned: list[dict] = []
    dropped_outliers = 0
    imputed_count = 0

    for r in raw_rows:
        ps = float(r["Performance_Score"])
        had_missing = (r["Completion_Time"] == "" or r["Feedback_Rating"] == "" or r["Attendance"] == "")
        if had_missing:
            imputed_count += 1

        ct = float(r["Completion_Time"]) if r["Completion_Time"] != "" else med_ct
        fr = float(r["Feedback_Rating"]) if r["Feedback_Rating"] != "" else med_fr
        at = float(r["Attendance"]) if r["Attendance"] != "" else med_at

        # Drop absurd data-entry anomalies (e.g., INT0011: Attendance <= 15% while Performance_Score > 75)
        if at < 15.0 and ps > 75.0:
            dropped_outliers += 1
            continue
        if at < 5.0:
            dropped_outliers += 1
            continue

        cleaned.append(
            {
                "intern_id": r["Intern_ID"],
                "completion_time": round(ct, 2),
                "feedback_rating": round(fr, 2),
                "attendance": round(at, 2),
                "performance_score": round(ps, 2),
                "had_missing": had_missing,
            }
        )

    print(f"[Intern Pool] Loaded {len(raw_rows)} -> Cleaned {len(cleaned)} (dropped_outliers={dropped_outliers}, imputed={imputed_count})")
    return cleaned


def load_extended_hr_pool(rng: random.Random) -> dict[tuple[str, int], list[dict]]:
    """Group university-level records (Bachelor/Master) by (Department, potential_tier 0/1/2)."""
    path = RAW_DIR / "Extended_Employee_Performance_and_Productivity_Data.csv"
    by_dept: dict[str, list[dict]] = defaultdict(list)

    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            edu = r["Education_Level"]
            if edu not in ("Bachelor", "Master"):
                continue
            dept = r["Department"]
            proj_raw = int(float(r["Projects_Handled"]))
            train_raw = float(r["Training_Hours"])
            sick_raw = int(float(r["Sick_Days"]))
            hrs_week = int(float(r["Work_Hours_Per_Week"]))
            remote_pct = int(float(r["Remote_Work_Frequency"]))

            # Scale 30..60 corporate hours to realistic 24..45 intern hours/week
            intern_hrs = round(24 + (hrs_week - 30) * (21.0 / 30.0))
            work_mode = "Full-time" if intern_hrs >= 36 else "Part-time"
            tasks_per_month = round(proj_raw / 12.0, 2)
            sick_day_rate_pct = round(100.0 * sick_raw / ANNUAL_WORK_DAYS, 2)
            training_time_ratio_pct = round(100.0 * train_raw / (intern_hrs * ANNUAL_WEEKS), 2)

            # Composite initiative score for potential_class stratification
            potential_index = 0.65 * (train_raw / 99.0) + 0.35 * (proj_raw / 49.0)

            by_dept[dept].append(
                {
                    "ext_emp_id": r["Employee_ID"],
                    "department": dept,
                    "education_level": edu,
                    "work_mode": work_mode,
                    "work_hours_per_week": intern_hrs,
                    "remote_work_pct": remote_pct,
                    "tasks_per_month": tasks_per_month,
                    "sick_day_rate_pct": sick_day_rate_pct,
                    "training_time_ratio_pct": training_time_ratio_pct,
                    "raw_projects_handled": proj_raw,
                    "raw_sick_days": sick_raw,
                    "raw_training_hours": train_raw,
                    "potential_index": potential_index,
                }
            )

    grouped: dict[tuple[str, int], list[dict]] = {}
    for dept, items in by_dept.items():
        items.sort(key=lambda x: x["potential_index"])
        n = len(items)
        t0 = items[: n // 3]
        t1 = items[n // 3 : (2 * n) // 3]
        t2 = items[(2 * n) // 3 :]
        for tier, subset in [(0, t0), (1, t1), (2, t2)]:
            rng.shuffle(subset)
            grouped[(dept, tier)] = subset

    total_kept = sum(len(v) for v in grouped.values())
    print(f"[Extended HR Pool] Stratified {total_kept} Bachelor/Master records across {len(by_dept)} departments x 3 potential tiers")
    return grouped


def load_ibm_behavior_pool(rng: random.Random) -> list[dict]:
    path = RAW_DIR / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
    rows: list[dict] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "ibm_emp_no": r["EmployeeNumber"],
                    "job_involvement": int(r["JobInvolvement"]),
                    "teamwork_satisfaction": int(r["RelationshipSatisfaction"]),
                }
            )
    rng.shuffle(rows)
    print(f"[IBM HR Pool] Loaded {len(rows)} behavioral records")
    return rows


# ---------------------------------------------------------------------------
# Pairing Engine (Criteria 1, 3, 4, 5, 6)
# ---------------------------------------------------------------------------


def assign_discrepancy_profile(
    perf_cls: int,
    pot_cls: int,
    signals: dict,
    rng: random.Random,
) -> str:
    """
    Criterion 6: ~80% Consistent, ~10% Leniency_Bias, ~5% Strict_Bias, ~5% Late_Bloomer.
    """
    # Category 7 ('Potential Gem': Low Perf, High Pot) naturally embodies Late_Bloomer / High-growth potential
    if perf_cls == 0 and pot_cls == 2:
        return "Late_Bloomer" if rng.random() < 0.65 else "Consistent"

    r = rng.random()
    if perf_cls in (0, 1):
        # Can exhibit Mentor Leniency Bias (high slider rating despite low/moderate output & critical review text)
        if r < 0.14:
            return "Leniency_Bias"
        if perf_cls == 1 and pot_cls == 2 and r < 0.22:
            return "Late_Bloomer"
        return "Consistent"
    else:
        # High performer (perf_cls == 2): can exhibit Strict Rater Bias (low slider rating despite high KPI)
        if r < 0.14:
            return "Strict_Bias"
        return "Consistent"


def select_intern_record(
    pool: list[dict],
    used_ids: set[str],
    perf_cls: int,
    pot_cls: int,
    profile: str,
    signals: dict,
    rng: random.Random,
) -> dict:
    """Match an unused row from intern_dataset_realistic.csv satisfying performance, profile & aspect rules."""

    # Target Performance_Score range by performance_class (P33=60.8, P67=74.9)
    if perf_cls == 0:
        ps_min, ps_max = 25.0, 62.5
    elif perf_cls == 1:
        ps_min, ps_max = 61.5, 76.0
    else:
        ps_min, ps_max = 75.0, 100.0

    # Target Feedback_Rating range by discrepancy profile
    if profile == "Leniency_Bias":
        fr_min, fr_max = 3.75, 5.00
    elif profile == "Strict_Bias":
        fr_min, fr_max = 1.30, 2.95
    else:
        if perf_cls == 0:
            fr_min, fr_max = 1.00, 2.75
        elif perf_cls == 1:
            fr_min, fr_max = 2.35, 3.85
        else:
            fr_min, fr_max = 3.50, 5.00

    # Attendance constraint (Criterion 5 & 6)
    if signals["attendance_issue"]:
        at_min, at_max = 25.0, 71.0
    elif perf_cls == 2 or (perf_cls == 1 and pot_cls == 2):
        # High-tier candidates mostly meet attendance >= 75%, with ~8% warning zone (62..74.9%)
        if rng.random() < 0.92:
            at_min, at_max = 75.0, 100.0
        else:
            at_min, at_max = 62.0, 74.9
    elif perf_cls == 0 and pot_cls == 0:
        at_min, at_max = 25.0, 82.0
    else:
        at_min, at_max = 58.0, 98.0

    # Completion time constraint (lower = faster)
    if signals["deadline_issue"]:
        ct_min, ct_max = 4.0, 7.0
    elif signals["punctual_positive"]:
        ct_min, ct_max = 1.0, 3.7
    else:
        if perf_cls == 0:
            ct_min, ct_max = 3.5, 7.0
        elif perf_cls == 1:
            ct_min, ct_max = 2.2, 5.5
        else:
            ct_min, ct_max = 1.0, 4.0

    # Progressive relaxation levels so we ALWAYS find a genuine unused record from intern_dataset_realistic.csv
    relax_levels = [
        (ps_min, ps_max, fr_min, fr_max, at_min, at_max, ct_min, ct_max),
        (ps_min - 2, ps_max + 2, fr_min - 0.25, fr_max + 0.25, at_min - 3, at_max + 3, 1.0, 7.0),
        (ps_min - 4, ps_max + 4, fr_min - 0.5, fr_max + 0.5, max(15.0, at_min - 8), min(100.0, at_max + 8), 1.0, 7.0),
        (ps_min - 6, ps_max + 6, 1.0, 5.0, 15.0, 100.0, 1.0, 7.0),
    ]

    for p_lo, p_hi, f_lo, f_hi, a_lo, a_hi, c_lo, c_hi in relax_levels:
        candidates = [
            r
            for r in pool
            if r["intern_id"] not in used_ids
            and p_lo <= r["performance_score"] <= p_hi
            and f_lo <= r["feedback_rating"] <= f_hi
            and a_lo <= r["attendance"] <= a_hi
            and c_lo <= r["completion_time"] <= c_hi
        ]
        if candidates:
            chosen = rng.choice(candidates)
            used_ids.add(chosen["intern_id"])
            return chosen

    # Fallback: closest unused by performance_score
    unused = [r for r in pool if r["intern_id"] not in used_ids]
    target_ps = 0.5 * (ps_min + ps_max)
    chosen = min(unused, key=lambda r: abs(r["performance_score"] - target_ps))
    used_ids.add(chosen["intern_id"])
    return chosen


def select_department(
    candidate_depts: list[str],
    dept_counts: Counter,
    rng: random.Random,
) -> str:
    """Pick among allowed departments while keeping all 9 industries evenly represented."""
    min_count = min(dept_counts[d] for d in candidate_depts)
    least_loaded = [d for d in candidate_depts if dept_counts[d] <= min_count + 2]
    chosen = rng.choice(least_loaded)
    dept_counts[chosen] += 1
    return chosen


def select_extended_record(
    ext_grouped: dict[tuple[str, int], list[dict]],
    used_ext_ids: set[str],
    dept: str,
    pot_cls: int,
    signals: dict,
    rng: random.Random,
) -> dict:
    pool = ext_grouped[(dept, pot_cls)]
    want_high_sick = signals["attendance_issue"]
    candidates = [
        r
        for r in pool
        if r["ext_emp_id"] not in used_ext_ids
        and (not want_high_sick or r["raw_sick_days"] >= 6)
        and (signals["attendance_issue"] or r["raw_sick_days"] <= 12)
    ]
    if not candidates:
        candidates = [r for r in pool if r["ext_emp_id"] not in used_ext_ids]
    chosen = rng.choice(candidates[:40]) if len(candidates) > 40 else rng.choice(candidates)
    used_ext_ids.add(chosen["ext_emp_id"])
    return chosen


def select_ibm_record(
    ibm_pool: list[dict],
    pot_cls: int,
    signals: dict,
    rng: random.Random,
) -> dict:
    # JobInvolvement (1..4) aligned with potential_class
    if pot_cls == 0:
        ji_allowed = {1, 2}
    elif pot_cls == 1:
        ji_allowed = {2, 3}
    else:
        ji_allowed = {3, 4}

    # RelationshipSatisfaction (1..4) aligned with teamwork text signals
    if signals["teamwork_praise"]:
        tw_allowed = {3, 4}
    elif signals["teamwork_issue"]:
        tw_allowed = {1, 2}
    else:
        tw_allowed = {2, 3, 4} if pot_cls >= 1 else {1, 2, 3}

    candidates = [
        r
        for r in ibm_pool
        if r["job_involvement"] in ji_allowed and r["teamwork_satisfaction"] in tw_allowed
    ]
    if not candidates:
        candidates = ibm_pool
    return rng.choice(candidates)


def compute_targets(
    nine_box_label: int,
    perf_cls: int,
    pot_cls: int,
    intern_rec: dict,
    ext_rec: dict,
    ibm_rec: dict,
) -> tuple[str, int, float]:
    """
    Criterion 6: 3-class decision_label & continuous readiness_score (0..100).
      nine_box_label 0..8 corresponds to Category 1..9:
        Cat 1 (0): Low/Low       -> End_No_Offer
        Cat 2 (1): Mod/Low       -> End_No_Offer
        Cat 3 (2): High/Low      -> Extend_Internship
        Cat 4 (3): Low/Mod       -> End_No_Offer
        Cat 5 (4): Mod/Mod       -> Extend_Internship
        Cat 6 (5): High/Mod      -> Convert_Fulltime (if Attendance >= 75%)
        Cat 7 (6): Low/High      -> Extend_Internship ('Potential Gem')
        Cat 8 (7): Mod/High      -> Convert_Fulltime (if Attendance >= 75%)
        Cat 9 (8): High/High     -> Convert_Fulltime (if Attendance >= 75%)
    """
    cat_num = nine_box_label + 1
    att = intern_rec["attendance"]

    if att < 60.0:
        decision = "End_No_Offer"
    elif cat_num in (6, 8, 9):
        if att >= 75.0:
            decision = "Convert_Fulltime"
        else:
            decision = "Extend_Internship"
    elif cat_num in (3, 5, 7):
        decision = "Extend_Internship"
    else:  # Category 1, 2, 4
        decision = "End_No_Offer"

    label_to_id = {
        "End_No_Offer": 0,
        "Extend_Internship": 1,
        "Convert_Fulltime": 2,
    }

    # Holistic readiness_score (0..100) combining execution, potential, and discipline
    exec_comp = 0.45 * intern_rec["performance_score"]
    pot_comp = 11.0 * pot_cls + 0.0875 * ext_rec["raw_training_hours"] + 1.5 * ibm_rec["job_involvement"]
    att_comp = 0.15 * att + 1.5 * ibm_rec["teamwork_satisfaction"]
    raw_score = exec_comp + pot_comp + att_comp
    readiness_score = round(max(15.0, min(99.0, raw_score)), 2)

    return decision, label_to_id[decision], readiness_score


# ---------------------------------------------------------------------------
# Main Pipeline Execution
# ---------------------------------------------------------------------------


def process_all() -> None:
    rng = random.Random(SEED)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    intern_pool = load_intern_pool()
    rng.shuffle(intern_pool)
    ext_grouped = load_extended_hr_pool(rng)
    ibm_pool = load_ibm_behavior_pool(rng)

    used_intern_ids: set[str] = set()
    used_ext_ids: set[str] = set()

    split_files = [
        ("train", RAW_DIR / "archive" / "train_set.csv"),
        ("val", RAW_DIR / "archive" / "validation_set.csv"),
        ("test", RAW_DIR / "archive" / "test_set.csv"),
    ]

    ml_fieldnames = [
        "candidate_id",
        "department",
        "education_level",
        "work_mode",
        "work_hours_per_week",
        "remote_work_pct",
        "tasks_per_month",
        "completion_time",
        "attendance_rate",
        "sick_day_rate_pct",
        "training_time_ratio_pct",
        "job_involvement",
        "teamwork_satisfaction",
        "mentor_rating",
        "kpi_execution_score",
        "mentor_review_text",
        "readiness_score",
        "decision_label",
        "decision_id",
    ]

    audit_fieldnames = [
        "candidate_id",
        "split",
        "source_review_id",
        "source_intern_id",
        "source_ext_emp_id",
        "source_ibm_emp_no",
        "nine_box_category",
        "performance_class",
        "potential_class",
        "reviewed_human",
        "pairing_profile",
        "is_domain_specific_text",
        "scrubbed_label_leak",
        "raw_projects_handled",
        "raw_sick_days",
        "raw_training_hours",
        "decision_label",
    ]

    all_ml_rows: dict[str, list[dict]] = {}
    all_audit_rows: list[dict] = []
    dropped_log: list[dict] = []
    stats_summary: dict = {"splits": {}, "cleaning": {}}

    cand_counter = 1
    total_raw = 0
    total_off_domain = 0
    total_scrubbed = 0
    total_too_short = 0
    global_seen_texts: set[str] = set()

    # Process test -> val -> train first for deduplication priority so test/val stay intact,
    # then write outputs in standard train, val, test order.
    dedup_order = [
        ("test", RAW_DIR / "archive" / "test_set.csv"),
        ("val", RAW_DIR / "archive" / "validation_set.csv"),
        ("train", RAW_DIR / "archive" / "train_set.csv"),
    ]

    for split_name, csv_path in dedup_order:
        with csv_path.open("r", encoding="utf-8", errors="replace") as f:
            raw_reviews = list(csv.DictReader(f))

        dept_counts: Counter = Counter()
        split_ml: list[dict] = []

        for row in raw_reviews:
            total_raw += 1
            rev_id = row["id"].strip()
            text = fix_encoding(row["feedback"])

            # 1) Filter off-domain sports/school noise
            off_reason = is_off_domain(text)
            if off_reason:
                total_off_domain += 1
                dropped_log.append(
                    {"split": split_name, "review_id": rev_id, "reason": f"off_domain:{off_reason}", "snippet": text[:140]}
                )
                continue

            # 2) Scrub explicit 9-box category leakage phrases
            text, was_scrubbed = scrub_label_leakage(text)
            if was_scrubbed:
                total_scrubbed += 1

            # 3) Anonymize person_name -> [INTERN] (including 1-edit-distance MTurk spelling typos)
            text = anonymize_person_name(text, row.get("person_name", ""))

            # Filter degenerate ultra-short or cross-split duplicate texts
            norm_key = re.sub(r"\W+", "", text.lower())
            if len(text) < 45 or norm_key in global_seen_texts:
                total_too_short += 1
                dropped_log.append(
                    {"split": split_name, "review_id": rev_id, "reason": "too_short_or_cross_split_dup", "snippet": text[:140]}
                )
                continue
            global_seen_texts.add(norm_key)

            nine_box_label = int(row["label"])
            perf_cls = int(row["performance_class"])
            pot_cls = int(row["potential_class"])

            signals = detect_text_signals(text)
            profile = assign_discrepancy_profile(perf_cls, pot_cls, signals, rng)

            intern_rec = select_intern_record(
                intern_pool, used_intern_ids, perf_cls, pot_cls, profile, signals, rng
            )
            dept = select_department(signals["candidate_depts"], dept_counts, rng)
            ext_rec = select_extended_record(ext_grouped, used_ext_ids, dept, pot_cls, signals, rng)
            ibm_rec = select_ibm_record(ibm_pool, pot_cls, signals, rng)

            decision_label, decision_id, readiness_score = compute_targets(
                nine_box_label, perf_cls, pot_cls, intern_rec, ext_rec, ibm_rec
            )

            cand_id = f"CAND_{cand_counter:04d}"
            cand_counter += 1

            ml_row = {
                "candidate_id": cand_id,
                "department": dept,
                "education_level": ext_rec["education_level"],
                "work_mode": ext_rec["work_mode"],
                "work_hours_per_week": ext_rec["work_hours_per_week"],
                "remote_work_pct": ext_rec["remote_work_pct"],
                "tasks_per_month": ext_rec["tasks_per_month"],
                "completion_time": intern_rec["completion_time"],
                "attendance_rate": intern_rec["attendance"],
                "sick_day_rate_pct": ext_rec["sick_day_rate_pct"],
                "training_time_ratio_pct": ext_rec["training_time_ratio_pct"],
                "job_involvement": ibm_rec["job_involvement"],
                "teamwork_satisfaction": ibm_rec["teamwork_satisfaction"],
                "mentor_rating": intern_rec["feedback_rating"],
                "kpi_execution_score": intern_rec["performance_score"],
                "mentor_review_text": text,
                "readiness_score": readiness_score,
                "decision_label": decision_label,
                "decision_id": decision_id,
            }
            split_ml.append(ml_row)

            all_audit_rows.append(
                {
                    "candidate_id": cand_id,
                    "split": split_name,
                    "source_review_id": rev_id,
                    "source_intern_id": intern_rec["intern_id"],
                    "source_ext_emp_id": ext_rec["ext_emp_id"],
                    "source_ibm_emp_no": ibm_rec["ibm_emp_no"],
                    "nine_box_category": row["nine_box_category"],
                    "performance_class": perf_cls,
                    "potential_class": pot_cls,
                    "reviewed_human": row.get("reviewed", ""),
                    "pairing_profile": profile,
                    "is_domain_specific_text": signals["is_domain_specific"],
                    "scrubbed_label_leak": was_scrubbed,
                    "raw_projects_handled": ext_rec["raw_projects_handled"],
                    "raw_sick_days": ext_rec["raw_sick_days"],
                    "raw_training_hours": ext_rec["raw_training_hours"],
                    "decision_label": decision_label,
                }
            )

        all_ml_rows[split_name] = split_ml

        # Save split CSV
        out_split = PROCESSED_DIR / f"{split_name}.csv"
        with out_split.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=ml_fieldnames)
            writer.writeheader()
            writer.writerows(split_ml)

        stats_summary["splits"][split_name] = {
            "count": len(split_ml),
            "labels": dict(Counter(r["decision_label"] for r in split_ml)),
            "departments": dict(Counter(r["department"] for r in split_ml)),
            "profiles": dict(
                Counter(a["pairing_profile"] for a in all_audit_rows if a["split"] == split_name)
            ),
        }
        print(f"[{split_name.upper()}] Saved {len(split_ml)} records -> {out_split.name} | labels={stats_summary['splits'][split_name]['labels']}")

    # Save full merged dataset (with split column) for convenient EDA
    full_path = PROCESSED_DIR / "benchmark_intern_multimodal_full.csv"
    with full_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split"] + ml_fieldnames)
        writer.writeheader()
        for sp in ("train", "val", "test"):
            for r in all_ml_rows[sp]:
                writer.writerow({"split": sp, **r})

    # Save lineage & audit metadata separately (prevents ground-truth 9-box leakage during training)
    audit_path = PROCESSED_DIR / "lineage_and_audit.csv"
    with audit_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=audit_fieldnames)
        writer.writeheader()
        writer.writerows(all_audit_rows)

    # Save dropped rows log for KLTN reproducibility
    dropped_path = PROCESSED_DIR / "dropped_reviews_log.csv"
    with dropped_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "review_id", "reason", "snippet"])
        writer.writeheader()
        writer.writerows(dropped_log)

    stats_summary["cleaning"] = {
        "total_raw_reviews": total_raw,
        "dropped_off_domain": total_off_domain,
        "dropped_short_or_dup": total_too_short,
        "scrubbed_label_leakage_phrases": total_scrubbed,
        "final_total_records": sum(len(v) for v in all_ml_rows.values()),
        "overall_profiles": dict(Counter(a["pairing_profile"] for a in all_audit_rows)),
        "overall_labels": dict(Counter(a["decision_label"] for a in all_audit_rows)),
        "overall_departments": dict(
            Counter(r["department"] for sp in ("train", "val", "test") for r in all_ml_rows[sp])
        ),
    }

    stats_path = PROCESSED_DIR / "dataset_summary.json"
    stats_path.write_text(json.dumps(stats_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Total clean paired records: {stats_summary['cleaning']['final_total_records']}")
    print("Overall Profiles:", stats_summary["cleaning"]["overall_profiles"])
    print("Overall Labels:", stats_summary["cleaning"]["overall_labels"])


if __name__ == "__main__":
    process_all()
