
from pathlib import Path
import sqlite3
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "benchmarks" / "hr_analytics"
DB_PATH = DATA_DIR / "hr_analytics.db"

TABLE_FILES = {
    "departments": "departments.csv",
    "employees": "employees.csv",
    "performance_reviews": "performance_reviews.csv",
    "attendance_monthly": "attendance_monthly.csv",
}


def create_database():
    print("Creating HR Analytics database...")

    if DB_PATH.exists():
        raise FileExistsError(
            f"Database already exists: {DB_PATH}\n"
            "Rename or remove it before running this script again."
        )

    for filename in TABLE_FILES.values():
        if not (DATA_DIR / filename).exists():
            raise FileNotFoundError(f"Missing file: {filename}")

    temp_db = DB_PATH.with_name("hr_analytics_temp.db")

    if temp_db.exists():
        temp_db.unlink()

    conn = sqlite3.connect(temp_db)

    try:
        conn.execute("PRAGMA foreign_keys = ON")

        conn.executescript("""
            CREATE TABLE departments (
                department_id INTEGER PRIMARY KEY,
                department_name TEXT NOT NULL,
                location TEXT NOT NULL,
                annual_budget REAL NOT NULL
            );

            CREATE TABLE employees (
                employee_id INTEGER PRIMARY KEY,
                department_id INTEGER NOT NULL,
                manager_id INTEGER,
                job_title TEXT NOT NULL,
                hire_date TEXT NOT NULL,
                termination_date TEXT,
                employment_status TEXT NOT NULL,
                salary REAL NOT NULL CHECK (salary > 0),
                FOREIGN KEY (department_id)
                    REFERENCES departments(department_id),
                FOREIGN KEY (manager_id)
                    REFERENCES employees(employee_id)
                    DEFERRABLE INITIALLY DEFERRED
            );

            CREATE TABLE performance_reviews (
                review_id INTEGER PRIMARY KEY,
                employee_id INTEGER NOT NULL,
                review_date TEXT NOT NULL,
                performance_score REAL NOT NULL
                    CHECK (performance_score BETWEEN 1 AND 5),
                rating TEXT NOT NULL,
                bonus_amount REAL NOT NULL,
                FOREIGN KEY (employee_id)
                    REFERENCES employees(employee_id)
            );

            CREATE TABLE attendance_monthly (
                attendance_id INTEGER PRIMARY KEY,
                employee_id INTEGER NOT NULL,
                period_month TEXT NOT NULL,
                working_days INTEGER NOT NULL,
                present_days INTEGER NOT NULL,
                absent_days INTEGER NOT NULL,
                leave_days INTEGER NOT NULL,
                hours_worked REAL NOT NULL,
                attendance_rate REAL NOT NULL,
                FOREIGN KEY (employee_id)
                    REFERENCES employees(employee_id)
            );

            CREATE INDEX idx_employees_department
                ON employees(department_id);

            CREATE INDEX idx_employees_manager
                ON employees(manager_id);

            CREATE INDEX idx_reviews_employee
                ON performance_reviews(employee_id);

            CREATE INDEX idx_attendance_employee
                ON attendance_monthly(employee_id);
        """)

        for table_name, filename in TABLE_FILES.items():
            file_path = DATA_DIR / filename
            df = pd.read_csv(file_path)

            columns = list(df.columns)
            placeholders = ", ".join(["?"] * len(columns))
            column_names = ", ".join(
                f'"{column}"' for column in columns
            )

            insert_sql = (
                f'INSERT INTO "{table_name}" '
                f'({column_names}) VALUES ({placeholders})'
            )

            rows = []
            for record in df.itertuples(index=False, name=None):
                clean_record = []
                for value in record:
                    if pd.isna(value):
                        clean_record.append(None)
                    elif hasattr(value, "item"):
                        clean_record.append(value.item())
                    else:
                        clean_record.append(value)

                rows.append(tuple(clean_record))

            conn.executemany(insert_sql, rows)

            print(f"{table_name}: {len(rows)} records inserted")

        conn.commit()

        print("\nDATABASE VALIDATION")

        for table_name in TABLE_FILES:
            count = conn.execute(
                f'SELECT COUNT(*) FROM "{table_name}"'
            ).fetchone()[0]

            print(f"{table_name}: {count} records")

        foreign_key_errors = conn.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        integrity = conn.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        if foreign_key_errors:
            raise RuntimeError(
                f"Foreign key errors found: {foreign_key_errors}"
            )

        if integrity != "ok":
            raise RuntimeError(f"Database integrity error: {integrity}")

        conn.close()
        conn = None

        temp_db.replace(DB_PATH)

        print("\nDatabase created successfully!")
        print(f"Location: {DB_PATH}")
        print("Foreign keys: PASS")
        print("Database integrity: PASS")

    except Exception:
        if conn is not None:
            conn.close()

        if temp_db.exists():
            temp_db.unlink()

        raise


if __name__ == "__main__":
    create_database()
