
import csv
import random
from calendar import monthrange
from datetime import date, timedelta
from pathlib import Path

random.seed(42)

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "benchmarks" / "hr_analytics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEPARTMENTS = [
    (1, "Engineering", "Bengaluru", 5200000),
    (2, "Sales", "Mumbai", 4100000),
    (3, "Marketing", "Delhi", 2800000),
    (4, "Finance", "Gurugram", 3500000),
    (5, "Human Resources", "Pune", 2200000),
    (6, "Operations", "Hyderabad", 4600000),
    (7, "Customer Support", "Chennai", 3000000),
    (8, "Product", "Bengaluru", 3900000),
]

JOB_TITLES = [
    "Analyst", "Associate", "Senior Associate",
    "Specialist", "Team Lead"
]


def random_date(start, end):
    return start + timedelta(
        days=random.randint(0, (end - start).days)
    )


def write_csv(filename, rows):
    path = OUTPUT_DIR / filename

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"{filename}: {len(rows):,} rows")


departments = [
    {
        "department_id": d[0],
        "department_name": d[1],
        "location": d[2],
        "annual_budget": d[3]
    }
    for d in DEPARTMENTS
]


# ---------------- EMPLOYEES ----------------

employees = []

for employee_id in range(1001, 1601):

    department_id = random.choice(DEPARTMENTS)[0]

    hire_date = random_date(
        date(2019, 1, 1),
        date(2025, 12, 31)
    )

    termination_date = ""

    if (
        hire_date <= date(2024, 12, 31)
        and random.random() < 0.14
    ):
        termination_date = random_date(
            max(hire_date, date(2024, 1, 1)),
            date(2025, 12, 31)
        ).isoformat()

    employees.append({
        "employee_id": employee_id,
        "department_id": department_id,
        "manager_id": "",
        "job_title": random.choice(JOB_TITLES),
        "hire_date": hire_date.isoformat(),
        "termination_date": termination_date,
        "employment_status": (
            "Terminated" if termination_date else "Active"
        ),
        "salary": random.randrange(42000, 185001, 1000)
    })


# Assign one manager per department.

manager_by_department = {}

for department in DEPARTMENTS:

    members = [
        e for e in employees
        if e["department_id"] == department[0]
    ]

    manager = min(members, key=lambda e: e["hire_date"])

    manager_by_department[department[0]] = manager["employee_id"]
    manager["job_title"] = "Department Manager"


for employee in employees:

    if employee["employee_id"] != manager_by_department[
        employee["department_id"]
    ]:
        employee["manager_id"] = manager_by_department[
            employee["department_id"]
        ]


# ---------------- PERFORMANCE REVIEWS ----------------

reviews = []
review_id = 1

rating_map = {
    1: "Poor",
    2: "Needs Improvement",
    3: "Meets Expectations",
    4: "Exceeds Expectations",
    5: "Outstanding"
}

bonus_rates = {
    1: 0.00,
    2: 0.01,
    3: 0.03,
    4: 0.06,
    5: 0.10
}

for employee in employees:

    hire_date = date.fromisoformat(employee["hire_date"])

    termination = (
        date.fromisoformat(employee["termination_date"])
        if employee["termination_date"] else None
    )

    for review_date in [
        date(2024, 6, 30),
        date(2024, 12, 31),
        date(2025, 6, 30),
        date(2025, 12, 31)
    ]:

        if hire_date <= review_date and (
            termination is None or termination >= review_date
        ):

            score = random.choices(
                [1, 2, 3, 4, 5],
                weights=[5, 12, 43, 28, 12]
            )[0]

            reviews.append({
                "review_id": review_id,
                "employee_id": employee["employee_id"],
                "review_date": review_date.isoformat(),
                "performance_score": score,
                "rating": rating_map[score],
                "bonus_amount": round(
                    employee["salary"] * bonus_rates[score], 2
                )
            })

            review_id += 1


# ---------------- MONTHLY ATTENDANCE ----------------

attendance = []
attendance_id = 1

for employee in employees:

    hire_date = date.fromisoformat(employee["hire_date"])

    termination = (
        date.fromisoformat(employee["termination_date"])
        if employee["termination_date"] else None
    )

    for year in (2024, 2025):

        for month in range(1, 13):

            period = date(year, month, 1)

            last_day = date(
                year, month, monthrange(year, month)[1]
            )

            if hire_date > last_day:
                continue

            if termination is not None and termination < period:
                continue

            working_days = random.randint(20, 23)

            absent_days = random.randint(
                0, min(3, working_days)
            )

            leave_days = random.randint(
                0, min(2, working_days - absent_days)
            )

            present_days = (
                working_days - absent_days - leave_days
            )

            attendance.append({
                "attendance_id": attendance_id,
                "employee_id": employee["employee_id"],
                "period_month": period.strftime("%Y-%m"),
                "working_days": working_days,
                "present_days": present_days,
                "absent_days": absent_days,
                "leave_days": leave_days,
                "hours_worked": present_days * 8,
                "attendance_rate": round(
                    present_days / working_days * 100, 2
                )
            })

            attendance_id += 1


# ---------------- SAVE DATASETS ----------------

write_csv("departments.csv", departments)
write_csv("employees.csv", employees)
write_csv("performance_reviews.csv", reviews)
write_csv("attendance_monthly.csv", attendance)

print(f"\nHR benchmark files created in: {OUTPUT_DIR}")
