import re
from typing import Any, Dict, List
_CONTRACTIONS = {
    "aint": "ain't",
    "arent": "aren't",
    "cant": "can't",
    "couldve": "could've",
    "couldnt": "couldn't",
    "couldnt've": "couldn't've",
    "couldn'tve": "couldn't've",
    "didnt": "didn't",
    "doesnt": "doesn't",
    "dont": "don't",
    "hadnt": "hadn't",
    "hadnt've": "hadn't've",
    "hadn'tve": "hadn't've",
    "hasnt": "hasn't",
    "havent": "haven't",
    "hed": "he'd",
    "hed've": "he'd've",
    "he'dve": "he'd've",
    "hes": "he's",
    "howd": "how'd",
    "howll": "how'll",
    "hows": "how's",
    "id've": "I'd've",
    "i'dve": "I'd've",
    "im": "I'm",
    "ive": "I've",
    "isnt": "isn't",
    "itd": "it'd",
    "itd've": "it'd've",
    "it'dve": "it'd've",
    "itll": "it'll",
    "lets": "let's",
    "maam": "ma'am",
    "mightnt": "mightn't",
    "mightnt've": "mightn't've",
    "mightn'tve": "mightn't've",
    "mightve": "might've",
    "mustnt": "mustn't",
    "mustve": "must've",
    "neednt": "needn't",
    "notve": "not've",
    "oclock": "o'clock",
    "oughtnt": "oughtn't",
    "ow's'at": "'ow's'at",
    "'ows'at": "'ow's'at",
    "'ow'sat": "'ow's'at",
    "shant": "shan't",
    "shed've": "she'd've",
    "she'dve": "she'd've",
    "she's": "she's",
    "shouldve": "should've",
    "shouldnt": "shouldn't",
    "shouldnt've": "shouldn't've",
    "shouldn'tve": "shouldn't've",
    "somebodyd": "somebody'd",
    "somebodyd've": "somebody'd've",
    "somebody'dve": "somebody'd've",
    "somebodyll": "somebody'll",
    "somebodys": "somebody's",
    "someoned": "someone'd",
    "someoned've": "someone'd've",
    "someone'dve": "someone'd've",
    "someonell": "someone'll",
    "someones": "someone's",
    "somethingd": "something'd",
    "somethingd've": "something'd've",
    "something'dve": "something'd've",
    "somethingll": "something'll",
    "thats": "that's",
    "thered": "there'd",
    "thered've": "there'd've",
    "there'dve": "there'd've",
    "therere": "there're",
    "theres": "there's",
    "theyd": "they'd",
    "theyd've": "they'd've",
    "they'dve": "they'd've",
    "theyll": "they'll",
    "theyre": "they're",
    "theyve": "they've",
    "twas": "'twas",
    "wasnt": "wasn't",
    "wed've": "we'd've",
    "we'dve": "we'd've",
    "weve": "we've",
    "werent": "weren't",
    "whatll": "what'll",
    "whatre": "what're",
    "whats": "what's",
    "whatve": "what've",
    "whens": "when's",
    "whered": "where'd",
    "wheres": "where's",
    "whereve": "where've",
    "whod": "who'd",
    "whod've": "who'd've",
    "who'dve": "who'd've",
    "wholl": "who'll",
    "whos": "who's",
    "whove": "who've",
    "whyll": "why'll",
    "whyre": "why're",
    "whys": "why's",
    "wont": "won't",
    "wouldve": "would've",
    "wouldnt": "wouldn't",
    "wouldnt've": "wouldn't've",
    "wouldn'tve": "wouldn't've",
    "yall": "y'all",
    "yall'll": "y'all'll",
    "y'allll": "y'all'll",
    "yall'd've": "y'all'd've",
    "y'alld've": "y'all'd've",
    "y'all'dve": "y'all'd've",
    "youd": "you'd",
    "youd've": "you'd've",
    "you'dve": "you'd've",
    "youll": "you'll",
    "youre": "you're",
    "youve": "you've",
}

_NUMBER_MAP = {
    "none": "0",
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}

_ARTICLES = {"a", "an", "the"}
_COMMA_BETWEEN_DIGITS = re.compile(r"(?<=\d),(?=\d)")
_PERIOD_NOT_DECIMAL = re.compile(r"(?<!\d)\.(?!\d)|(?<!\d)\.|\.(?!\d)")
_PUNCT = re.compile(r"([!\"#$%&'()*+,/:;<=>?@\[\\\]^_`{|}~-])")

def _normalize(text: str) -> str:
    text = str(text).lower().strip().replace("\n", " ").replace("\t", " ")
    text = _COMMA_BETWEEN_DIGITS.sub("", text)
    text = _PERIOD_NOT_DECIMAL.sub("", text)
    text = _PUNCT.sub(" ", text)

    normalized_tokens = []
    for token in text.split():
        token = _NUMBER_MAP.get(token, token)
        if token in _ARTICLES:
            continue
        token = _CONTRACTIONS.get(token, token)
        normalized_tokens.append(token)

    return " ".join(normalized_tokens)

def exact_match(pred: str, gt: str) -> float:
    return 1.0 if _normalize(pred) == _normalize(gt) else 0.0

def vqa_soft_accuracy(pred: str, gts: List[str]) -> float:
    """
    Approximate the official VQA evaluator.

    For each annotator answer, compare the prediction against the other answers,
    score with min(matches / 3, 1), then average across annotators.
    """
    if not gts:
        return 0.0

    normalized_pred = _normalize(pred)
    normalized_gts = [_normalize(gt) for gt in gts]

    accuracies = []
    for idx in range(len(normalized_gts)):
        other_answers = normalized_gts[:idx] + normalized_gts[idx + 1 :]
        match_count = sum(1 for answer in other_answers if answer == normalized_pred)
        accuracies.append(min(1.0, match_count / 3.0))

    return sum(accuracies) / len(accuracies)

def parse_answers(example: Dict[str, Any]) -> List[str]:
    if "answers" in example and isinstance(example["answers"], list):
        return [str(x) for x in example["answers"]]
    return [str(example["answer"])]
