import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def analyzeActivityPatterns(data):
    """Visualize average hours spent in various daily activities."""
    activity_columns = [
        'work_hours',
        'shopping_hours',
        'entertainment_hours',
        'social_media_hours',
        'public_events_hours'
    ]

    activity_duration = data[activity_columns].mean().sort_values(ascending=False)

    plt.figure(figsize=(10, 5))
    activity_duration.plot(kind='bar', color='skyblue')
    plt.title('Average Hours Spent on Different Activities')
    plt.xlabel('Activity Type')
    plt.ylabel('Average Hours per Day')
    plt.tight_layout()
    plt.show()


def analyzeEnergyUsage(data):
    """Visualize home energy consumption distribution."""
    plt.figure(figsize=(10, 5))
    sns.histplot(data['home_energy_consumption_kwh'], bins=20, color='green', kde=True)
    plt.title('Distribution of Home Energy Consumption')
    plt.xlabel('Energy Consumption (kWh)')
    plt.ylabel('Number of Citizens')
    plt.tight_layout()
    plt.show()


def analyzeCO2Emissions(data):
    """Visualize carbon footprint distribution."""
    plt.figure(figsize=(10, 5))
    sns.histplot(data['carbon_footprint_kgco2'], bins=20, color='orange', kde=True)
    plt.title('Distribution of Carbon Footprint')
    plt.xlabel('Carbon Footprint (kg CO2)')
    plt.ylabel('Number of Citizens')
    plt.tight_layout()
    plt.show()


def analyzePhysicalActivity(data):
    """Analyze relationship between steps walked and calories burned."""
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=data, x='steps_walked', y='calories_burned', hue='gender', alpha=0.7)
    plt.title('Steps Walked vs Calories Burned by Gender')
    plt.xlabel('Steps Walked')
    plt.ylabel('Calories Burned')
    plt.tight_layout()
    plt.show()


def analyzeSleepPatterns(data):
    """Visualize sleep duration across age groups."""
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=data, x='gender', y='sleep_hours')
    plt.title('Sleep Hours by Gender')
    plt.xlabel('Gender')
    plt.ylabel('Sleep Hours')
    plt.tight_layout()
    plt.show()


def main():
    file_path = 'data/cleaned/smart_city_citizen_activity_cleaned.csv'
    data = pd.read_csv(file_path)

    # Convert columns to lowercase and snake_case for consistency
    data.columns = [c.strip().lower() for c in data.columns]

    print("✅ Columns in dataset:", data.columns.tolist())
    print(data.head())

    analyzeActivityPatterns(data)
    analyzeEnergyUsage(data)
    analyzeCO2Emissions(data)
    analyzePhysicalActivity(data)
    analyzeSleepPatterns(data)


if __name__ == "__main__":
    main()
