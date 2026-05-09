def detect_confirmation(text: str):
    t = text.lower().strip()

    yes_words = {"yes", "y", "yeah", "yep", "sure", "ok", "okay", "go ahead", "please"}
    no_words = {"no", "n", "nope", "not now", "later"}

    if t in yes_words:
        return "yes"
    if t in no_words:
        return "no"
    return None