import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder

def preprocess_diabetes_data(input_path='data/raw/diabetic_data.csv', output_dir='data/split', n_hospitals=5):
    # Load dataset
    df = pd.read_csv(input_path)

    # Drop columns with massive missing values
    df.drop(columns=['weight', 'payer_code', 'medical_specialty'], inplace=True, errors='ignore')

    # Replace '?' with NaN
    df.replace('?', pd.NA, inplace=True)

    # Fill remaining missing values with mode (column-wise)
    for col in df.columns:
        if df[col].isna().sum() > 0:
            df[col] = df[col].fillna(df[col].mode(dropna=True)[0])

    # Binary target: readmitted <30 vs everything else
    df['readmitted'] = (df['readmitted'] == '<30').astype(int)

    # Drop duplicate patient records (keep first encounter)
    if 'patient_nbr' in df.columns:
        df = df.drop_duplicates(subset=['patient_nbr'], keep='first')

    # Drop identifiers (optional)
    df.drop(columns=['encounter_id', 'patient_nbr'], inplace=True, errors='ignore')

    # Encode all categorical columns
    cat_cols = df.select_dtypes(include='object').columns
    le = LabelEncoder()
    for col in cat_cols:
        try:
            df[col] = le.fit_transform(df[col].astype(str))
        except:
            print(f"Skipping encoding for: {col}")

    # Simulate hospitals (hospital_id = 0 to n_hospitals-1)
    df['hospital_id'] = df.index % n_hospitals

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Split into separate hospital CSVs
    for i in range(n_hospitals):
        df_h = df[df['hospital_id'] == i].drop(columns=['hospital_id'])
        df_h.to_csv(f"{output_dir}/hospital_{chr(65+i)}.csv", index=False)

    print(f"✅ Preprocessing done. Saved {n_hospitals} hospital files to '{output_dir}/'.")

# Example usage:
if __name__ == "__main__":
    preprocess_diabetes_data()
