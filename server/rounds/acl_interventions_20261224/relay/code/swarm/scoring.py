"""Parse final answers and score them without evaluating generated expressions."""
from collections import Counter
from fractions import Fraction
import ast
import re
import string

from .matharena_score import is_matharena, score_answer

ANSWER_LINE = re.compile(r"(?im)^[ \t]*(?:\*\*)?(?:final )?answer[ \t]*:(?:\*\*)?[ \t]*(.+)$")


def boxed(text):
    """Extract the last balanced TeX box, including nested brace groups."""
    for marker in reversed(list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))):
        start = marker.end()
        depth = 1
        for i in range(start, len(text)):
            if text[i] == "{" and text[i - 1] != "\\":
                depth += 1
            elif text[i] == "}" and text[i - 1] != "\\":
                depth -= 1
                if not depth:
                    return text[start:i].strip() or None
    return None


def parse(text, task):
    # Reasoning content must not supply the final answer when thinking is on.
    text = text.rsplit("</think>", 1)[-1]
    text = re.sub(r"<\|channel>thought.*?<channel\|>", "", text, flags=re.S)
    if task == "T4":
        blocks = re.findall(r"(?is)```(?:python|py)?[ \t]*\r?\n(.*?)```", text)
        candidate = (blocks[-1] if blocks else text).strip()
        try:
            tree = ast.parse(candidate)
        except (SyntaxError, ValueError):
            return None
        return candidate if tree.body else None
    tagged = ANSWER_LINE.findall(text)
    if task == "T2":
        answer = boxed(tagged[-1] if tagged else text)
        if answer is not None:
            return answer
    return tagged[-1].strip().strip("*").strip() or None if tagged else None


def qa_normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def qa_f1(prediction, reference):
    pred, gold = prediction.split(), reference.split()
    if not pred or not gold or ({prediction, reference} & {"yes", "no", "no answer"}):
        return float(prediction == reference)
    overlap = sum((Counter(pred) & Counter(gold)).values())
    return 2 * overlap / (len(pred) + len(gold))


def math_normalize(text):
    text = text.strip().strip("$").replace("−", "-")
    text = re.sub(r"\\(?:left|right|displaystyle)\b|\\[,;! ]", "", text)
    text = re.sub(r"\\[dt]frac", r"\\frac", text)
    text = re.sub(r"\\frac\s*([0-9])\s*([0-9])", r"\\frac{\1}{\2}", text)
    text = re.sub(r"\s+", "", text).rstrip(".")
    if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?", text):
        text = text.replace(",", "")
    ratio = re.fullmatch(r"(-?)\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}", text)
    try:
        if ratio:
            sign, numerator, denominator = ratio.groups()
            value = Fraction(int(numerator), int(denominator))
            return str(-value if sign else value)
        if re.fullmatch(r"[+-]?(?:\d+(?:/\d+|\.\d+)?|\.\d+)", text):
            return str(Fraction(text))
    except ZeroDivisionError:
        pass
    return text


def canonical(answer, task):
    if task == "T4":
        return answer.strip()
    return math_normalize(answer) if task == "T2" else qa_normalize(answer)


def score(answer, references, task):
    if answer is None:
        return 0.0, 0.0
    pred = canonical(answer, task)
    gold = [canonical(ref, task) for ref in references]
    exact = float(pred in gold)
    return exact, max(qa_f1(pred, ref) for ref in gold) if task in ("T1", "T5") else exact


def score_problem(answer, problem):
    if is_matharena(problem):
        result = float(score_answer(answer, problem).equal)
        return result, result
    if answer is None:
        return 0.0, 0.0
    if problem.task == "T4":
        from .coding_score import passes

        result = float(passes(answer, problem.coding_tests))
        return result, result
    return score(answer, problem.answers, problem.task)
