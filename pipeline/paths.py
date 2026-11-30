from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "outputs/revision"
FEATURE_ORDER = [
    "Hour_sin", "Hour_cos", "DayOfWeek_sin", "DayOfWeek_cos", "Month_sin", "Month_cos",
    "WeekOfYear_sin", "WeekOfYear_cos", "IsWeekend", "IsHoliday",
    "Outdoor_Temp", "Outdoor_RH", "Outdoor_WindSpeed", "Indoor_Temp_Avg", "Indoor_RH_Avg",
    "Indoor_Lux_Avg", "Indoor_Temp_mask", "Indoor_RH_mask", "Indoor_Lux_mask", "Total_kWh",
]
