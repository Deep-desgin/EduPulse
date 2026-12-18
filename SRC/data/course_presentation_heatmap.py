
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load dataset
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "Raw"

df = pd.read_csv(DATA_PATH / "studentInfo.csv")

# Calculate withdrawal rates
df["withdrawn"] = df["final_result"].eq("Withdrawn")

withdrawal_data = (
    df.groupby(["code_module", "code_presentation"])["withdrawn"]
    .mean()
    .mul(100)
    .unstack()
)

# Generate heatmap
plt.figure(figsize=(10, 6))

sns.heatmap(
    withdrawal_data,
    annot=True,
    fmt=".2f",
    cmap="YlOrRd",
    linewidths=0.5
)

plt.title("Course-wise Withdrawal Rate Across Presentations")
plt.xlabel("Presentation Period")
plt.ylabel("Course Module")

plt.tight_layout()
plt.show()

