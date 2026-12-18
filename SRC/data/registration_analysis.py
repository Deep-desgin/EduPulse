
import pandas as pd
from pathlib import Path

# Load dataset
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "Raw"

df = pd.read_csv(DATA_PATH / "studentInfo.csv")


# 1. Check duplicate registrations
registration_columns = [
    "id_student",
    "code_module",
    "code_presentation"
]

print("\n--- Duplicate Registrations ---")
print(df.duplicated(subset=registration_columns).sum())


# 2. Students registered in multiple modules/presentations
registrations = (
    df.groupby("id_student")
    .size()
    .value_counts()
    .sort_index()
)

print("\n--- Registrations per Student ---")
print(registrations)


# 3. Students registered more than once
multiple = df.groupby("id_student").size()

print("\n--- Multiple Registration Summary ---")
print("Students with multiple registrations:", (multiple > 1).sum())
print("Maximum registrations by one student:", multiple.max())


# 4. Check final outcome distribution
print("\n--- Final Result Distribution ---")
print(df["final_result"].value_counts())
