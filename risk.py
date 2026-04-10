from deepface import DeepFace

def ethical_risk_analysis(image_path, prompt, deepfake_label):
    risk = 0
    reasons = []

    # Deepfake detection
    if deepfake_label == "FAKE":
        risk += 40
        reasons.append("Detected as deepfake image")

    # Face detection
    try:
        DeepFace.analyze(
            img_path=image_path,
            actions=['emotion'],
            enforce_detection=False
        )
        risk += 30
        reasons.append("Face detected — possible identity misuse")
    except:
        pass

    # Prompt keyword risk
    risky_keywords = [
        "celebrity", "politician", "deepfake",
        "lookalike", "identity", "famous"
    ]

    if any(word in prompt.lower() for word in risky_keywords):
        risk += 30
        reasons.append("Prompt indicates impersonation risk")

    # Risk level
    if risk < 30:
        level = "LOW"
    elif risk < 70:
        level = "MEDIUM"
    else:
        level = "HIGH"

    return risk, level, reasons