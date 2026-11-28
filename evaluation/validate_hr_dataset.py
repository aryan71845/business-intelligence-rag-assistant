
import pandas as pd
from pathlib import Path

DATA_DIR = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "benchmarks"
    / "hr_analytics"
)

departments = pd.read_csv(DATA_DIR / "departments.csv")
employees = pd.read_csv(DATA_DIR / "employees.csv")
reviews = pd.read_csv(DATA_DIR / "performance_reviews.csv")
attendance = pd.read_csv(DATA_DIR / "attendance_monthly.csv")

print("\n========== HR DATASET VALIDATION ==========\n")

# 1. Record counts
print("RECORD COUNTS")
for name, frame in [
    ("Departments", departments),
    ("Employees", employees),
    ("Performance Reviews", reviews),
    ("Attendance", attendance)
]:
    print(f"{name}: {len(frame)}")

# 2. Duplicate primary keys
print("\nDUPLICATE PRIMARY KEYS")
for name, frame, key in [
    ("Departments", departments, "department_id"),
    ("Employees", employees, "employee_id"),
    ("Reviews", reviews, "review_id"),
    ("Attendance", attendance, "attendance_id")
]:
    duplicates = frame[key].duplicated().sum()
    print(f"{name}: {duplicates}")

# 3. Foreign-key validation
department_ids = set(departments["department_id"])
employee_ids = set(employees["employee_id"])

invalid_departments = (
    ~employees["department_id"].isin(department_ids)
).sum()

invalid_review_employees = (
    ~reviews["employee_id"].isin(employee_ids)
).sum()

invalid_attendance_employees = (
    ~attendance["employee_id"].isin(employee_ids)
).sum()

invalid_managers = (
    employees["manager_id"].notna()
    & ~employees["manager_id"].isin(employee_ids)
).sum()

print("\nFOREIGN KEY VALIDATION")
print("Invalid department references:", invalid_departments)
print("Invalid review employee references:", invalid_review_employees)
print("Invalid attendance employee references:", invalid_attendance_employees)
print("Invalid manager references:", invalid_managers)

# 4. Null values
print("\nNULL VALUES")
for name, frame in [
    ("Departments", departments),
    ("Employees", employees),
    ("Reviews", reviews),
    ("Attendance", attendance)
]:
    print(f"\n{name}")
    print(frame.isna().sum().to_string())

# 5. Business-rule validation
print("\nBUSINESS RULES")

invalid_scores = (
    ~reviews["performance_score"].between(1, 5)
).sum()

invalid_attendance = (
    (attendance["present_days"] < 0)
    | (attendance["absent_days"] < 0)
    | (attendance["leave_days"] < 0)
    | (
        attendance["present_days"]
        + attendance["absent_days"]
        + attendance["leave_days"]
        != attendance["working_days"]
    )
).sum()

invalid_salary = (employees["salary"] <= 0).sum()

print("Invalid performance scores:", invalid_scores)
print("Invalid attendance records:", invalid_attendance)
print("Invalid salaries:", invalid_salary)

# 6. Dataset summaries
print("\nDATASET SUMMARY")

print("\nEmployees by department:")
print(
    employees.merge(departments, on="department_id")
    ["department_name"]
    .value_counts()
    .to_string()
)

print("\nEmployment status:")
print(employees["employment_status"].value_counts().to_string())

print("\nPerformance rating distribution:")
print(reviews["rating"].value_counts().to_string())

print("\nAttendance date range:")
print(
    attendance["period_month"].min(),
    "to",
    attendance["period_month"].max()
)

print("\n========== VALIDATION COMPLETE ==========\n")
