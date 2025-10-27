import pandas as pd
import numpy as np

def loadRawData(filePath):
    """Load raw dataset from the provided file path."""
    data = pd.read_csv(filePath)
    print(f"✅ Data loaded successfully with {data.shape[0]} rows and {data.shape[1]} columns.")
    return data


def cleanData(data):
    """Clean the dataset and return a processed DataFrame."""
    # Standardize column names
    data.columns = [col.strip().replace(" ", "_").lower() for col in data.columns]

    # Remove duplicates
    data = data.drop_duplicates()

    # Fill missing numeric values with median
    for col in data.select_dtypes(include=[np.number]).columns:
        data[col] = data[col].fillna(data[col].median())

    # Fill missing categorical values with mode
    for col in data.select_dtypes(include=['object']).columns:
        data[col] = data[col].fillna(data[col].mode()[0])

    # Remove unrealistic values (example)
    if 'duration_minutes' in data.columns:
        data = data[data['duration_minutes'] > 0]

    print(f"✅ Data cleaned. Remaining rows: {data.shape[0]}")
    return data


def saveCleanedData(data, outputPath):
    """Save cleaned data to specified location."""
    data.to_csv(outputPath, index=False)
    print(f"💾 Cleaned data saved to {outputPath}")





if __name__ == "__main__":
    rawPath = "data/raw/smart_city_citizen_activity.csv"
    cleanedPath = "data/cleaned/smart_city_citizen_activity_cleaned.csv"

    df = loadRawData(rawPath)
    cleanedDf = cleanData(df)
    saveCleanedData(cleanedDf, cleanedPath)
