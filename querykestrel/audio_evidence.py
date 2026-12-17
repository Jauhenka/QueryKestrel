"""Extract transcript mentions with context; mentions are not answer requirements."""

import re

SMALL = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
WORD = "(?:" + "|".join(sorted(SMALL, key=len, reverse=True)) + "|hundred|thousand)"
PATTERN = re.compile(r"(?<!\w)(?:\d{1,6}|" + WORD + r"(?:[ -]+(?:and[ -]+)?" + WORD + r")*)(?!\w)", re.I)


def extract_number_mentions(transcript):
    if not isinstance(transcript, str) or len(transcript) > 12000:
        raise ValueError("invalid transcript")
    mentions = []
    for match in PATTERN.finditer(transcript):
        text = match.group()
        if text.isdigit():
            value = int(text)
        else:
            total = 0
            current = 0
            for word in re.split(r"[ -]+", text.lower()):
                if word == "and":
                    continue
                if word == "hundred":
                    current = max(current, 1) * 100
                elif word == "thousand":
                    total += max(current, 1) * 1000
                    current = 0
                else:
                    current += SMALL[word]
            value = total + current
        mentions.append(
            {
                "value": value,
                "text": text,
                "start": match.start(),
                "end": match.end(),
                "context": transcript[
                    max(0, match.start() - 80) : min(len(transcript), match.end() + 80)
                ],
            }
        )
        if len(mentions) >= 200:
            break
    return mentions


def detect_split_numbers(transcript):
    """Flag possible ASR splits; preserve alternatives without deciding what was spoken."""
    mentions = extract_number_mentions(transcript)
    candidates = []
    for first, second in zip(mentions, mentions[1:]):
        separator = transcript[first["end"] : second["start"]]
        if (
            first["text"].isdigit()
            and 100 <= first["value"] <= 990
            and first["value"] % 10 == 0
            and second["text"].lower() in SMALL
            and 1 <= second["value"] <= 9
            and separator
            and separator.isspace()
        ):
            candidates.append(
                {
                    "start": first["start"],
                    "end": second["end"],
                    "text": transcript[first["start"] : second["end"]],
                    "fragment_values": [first["value"], second["value"]],
                    "possible_combined_value": first["value"] + second["value"],
                    "interpretation": "uncertain; fragments may describe separate quantities or one spoken number",
                    "context": transcript[
                        max(0, first["start"] - 80) : min(len(transcript), second["end"] + 80)
                    ],
                }
            )
    return candidates
