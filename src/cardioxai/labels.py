"""Human-readable names for the clinical variables (used by the UI and the PDF)."""
LABELS = {
    "Age": "Age", "Sex": "Sex", "ChestPainType": "Chest pain", "RestingBP": "Resting BP",
    "Cholesterol": "Cholesterol", "FastingBS": "Fasting blood sugar > 120", "RestingECG": "Resting ECG",
    "MaxHR": "Max heart rate", "ExerciseAngina": "Exercise angina", "Oldpeak": "ST depression (Oldpeak)",
    "ST_Slope": "ST slope",
}
VALUE_NAMES = {
    "Sex": {"M": "male", "F": "female"},
    "ChestPainType": {"TA": "typical angina", "ATA": "atypical angina", "NAP": "non-anginal", "ASY": "asymptomatic"},
    "RestingECG": {"Normal": "normal", "ST": "ST-T abnormality", "LVH": "LV hypertrophy"},
    "ExerciseAngina": {"Y": "yes", "N": "no"},
    "ST_Slope": {"Up": "up", "Flat": "flat", "Down": "down"},
    "FastingBS": {0: "no", 1: "yes"},
}


def pretty_value(feature, value):
    if value is None or value == "unknown":
        return "unknown"
    try:
        if value != value:  # NaN
            return "unknown"
    except TypeError:
        pass
    names = VALUE_NAMES.get(feature)
    if names is not None:
        return names.get(value, value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)
