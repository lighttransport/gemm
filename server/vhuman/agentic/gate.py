"""Fixed-questionnaire gate: reject broken candidates before scoring; regenerate up to a cap, then fall back."""

# (question, answer that means "broken")
DEFAULT_QUESTIONS = (
    ('Does the back or side of the head show facial features (eyes, nose, mouth)? Answer Yes or No.', 'yes'),
    ('Is there hair, clothing, glasses or jewelry painted onto the skin? Answer Yes or No.', 'yes'),
    ('Are any eyelids doubled, torn, or is an eye missing? Answer Yes or No.', 'yes'),
    ('Is the number of visible ears implausible for this view (e.g. extra or misplaced ears)? Answer Yes or No.', 'yes'),
)


def yes_no(text):
    t = (text or '').strip().lower()
    if t.startswith('yes'):
        return 'yes'
    if t.startswith('no'):
        return 'no'
    return None


def run_gate(image, ask, questions=DEFAULT_QUESTIONS, checks=()):
    """ask(image, question) -> str. checks: extra callables image -> (ok, reason) (e.g. edit_guard).
    Returns (passed, answers). An unparseable answer counts as a failure (conservative)."""
    answers = []
    for q, bad in questions:
        a = yes_no(ask(image, q))
        answers.append({'q': q, 'a': a})
        if a is None or a == bad:
            return False, answers
    for c in checks:
        ok, reason = c(image)
        answers.append({'check': getattr(c, '__name__', 'check'), 'ok': bool(ok), 'reason': reason})
        if not ok:
            return False, answers
    return True, answers


def gated_generate(generate, ask, cap=8, fallback=None, log=None, **gate_kw):
    """generate(attempt) -> image. Returns (image, attempt, passed). After cap failures returns fallback()."""
    for attempt in range(cap):
        img = generate(attempt)
        ok, answers = run_gate(img, ask, **gate_kw)
        if log:
            log('gate', attempt=attempt, passed=ok, answers=answers)
        if ok:
            return img, attempt, True
    return (fallback() if fallback else None), cap, False
