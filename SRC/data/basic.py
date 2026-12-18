
# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Find the main project folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Locate the raw dataset folder
DATA_PATH = PROJECT_ROOT / "data" / "Raw"

# Load Student Information
df = pd.read_csv(DATA_PATH / "studentInfo.csv")

# Dataset Inspection
print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())
print(df.describe(include="all"))


