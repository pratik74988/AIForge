def validate_score(score):
    if score < 0 and score > 100:
        raise ValueError("Score must be between 0 and 100")

    return score