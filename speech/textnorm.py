"""Typed text -> the words as they are said, cut into pieces short enough for the model.

normalize(text)     numbers, times, money, common abbreviations and symbols written out (Thai or English)
split_chunks(text)  [(piece, pause in seconds after it), ...], already normalized
"""
import re
import unicodedata

from pythainlp import word_tokenize
from pythainlp.util import maiyamok, num_to_thaiword

THAI = re.compile(r"[฀-๿]")
# pieces the model is given at once: well inside the 12.8 s it was trained on
MAX_CHARS = {True: 80, False: 160}  # Thai, English

THAI_DIGITS = ["ศูนย์", "หนึ่ง", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า"]
THAI_ABBREVIATIONS = {
    "พ.ศ.": "พุทธศักราช", "ค.ศ.": "คริสต์ศักราช", "ดร.": "ด็อกเตอร์", "นพ.": "นายแพทย์", "พญ.": "แพทย์หญิง",
    "ผศ.": "ผู้ช่วยศาสตราจารย์", "รศ.": "รองศาสตราจารย์", "ศ.": "ศาสตราจารย์", "น.ส.": "นางสาว",
    "ด.ช.": "เด็กชาย", "ด.ญ.": "เด็กหญิง", "จ.": "จังหวัด", "อ.": "อำเภอ", "ต.": "ตำบล",
    "กทม.": "กรุงเทพมหานคร", "กม./ชม.": "กิโลเมตรต่อชั่วโมง", "กม.": "กิโลเมตร", "ซม.": "เซนติเมตร",
    "มม.": "มิลลิเมตร", "กก.": "กิโลกรัม", "ชม.": "ชั่วโมง", "โทร.": "โทรศัพท์",
}
MONTHS = ["มกราคม", "กุมภาพันธ์", "มีนาคม", "เมษายน", "พฤษภาคม", "มิถุนายน",
          "กรกฎาคม", "สิงหาคม", "กันยายน", "ตุลาคม", "พฤศจิกายน", "ธันวาคม"]
MONTH_SHORT = ["ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.", "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค."]

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


# ---------------------------------------------------------------- numbers

def english_int(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000:
        return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + english_int(n % 100))
    for size, name in ((10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= size:
            rest = n % size
            return english_int(n // size) + " " + name + ("" if rest == 0 else " " + english_int(rest))
    return ""


def english_year(n: int) -> str:
    if 2000 <= n <= 2009:
        return english_int(n)
    high, low = divmod(n, 100)
    return english_int(high) + (" hundred" if low == 0 else (" oh " if low < 10 else " ") + english_int(low))


def digits(s: str, thai: bool) -> str:
    """One by one, for phone numbers and codes."""
    names = THAI_DIGITS if thai else ONES
    return ("" if thai else " ").join(names[int(c)] for c in s if c.isdigit())


def number(s: str, thai: bool) -> str:
    """'1,234.50' or '-3' as words."""
    s = s.replace(",", "")
    sign = ("ลบ" if thai else "minus ") if s.startswith("-") else ""
    whole, _, fraction = s.lstrip("-").partition(".")
    if len(whole) > 12 or (len(whole) > 1 and whole.startswith("0")):
        said = digits(whole, thai)
    else:
        said = num_to_thaiword(int(whole)) if thai else english_int(int(whole))
    if fraction:
        said += ("จุด" + digits(fraction, True)) if thai else (" point " + digits(fraction, False))
    return sign + said


NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"


def _time(hour: int, minute: int, thai: bool) -> str:
    if thai:
        return num_to_thaiword(hour) + "นาฬิกา" + (num_to_thaiword(minute) + "นาที" if minute else "")
    if minute == 0:
        return english_int(hour) + " o'clock"
    return english_int(hour) + (" oh " if minute < 10 else " ") + english_int(minute)


def _thai(text: str) -> str:
    # dates: 14/12/2569 and 14 ธ.ค. 2569
    text = re.sub(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b",
                  lambda m: (f"{number(m[1], True)} {MONTHS[int(m[2]) - 1]} {number(m[3], True)}"
                             if 1 <= int(m[2]) <= 12 else m[0]), text)
    for short, full in zip(MONTH_SHORT, MONTHS):
        text = text.replace(short, full)
    for short in sorted(THAI_ABBREVIATIONS, key=len, reverse=True):
        # not in the middle of a Thai word: "จ." is จังหวัด only when it stands on its own
        text = re.sub(r"(?<![ก-๎])" + re.escape(short), THAI_ABBREVIATIONS[short], text)
    text = re.sub(r"(\d{1,2})[:.](\d{2})\s*น\.", lambda m: _time(int(m[1]), int(m[2]), True), text)
    text = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", lambda m: _time(int(m[1]), int(m[2]), True), text)
    text = re.sub(r"(?:฿\s*)(" + NUMBER + ")", lambda m: m[1] + "บาท", text)
    text = re.sub(r"(?:\$\s*)(" + NUMBER + ")", lambda m: m[1] + "ดอลลาร์", text)
    return text


def _english(text: str) -> str:
    for short, full in (("Mr.", "Mister"), ("Mrs.", "Missus"), ("Dr.", "Doctor"), ("Prof.", "Professor"),
                        ("e.g.", "for example"), ("i.e.", "that is"), ("etc.", "et cetera"), ("vs.", "versus")):
        text = re.sub(r"(?<![A-Za-z])" + re.escape(short), full, text)
    text = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", lambda m: _time(int(m[1]), int(m[2]), False), text)
    text = re.sub(r"([$฿£€])\s*(" + NUMBER + ")",
                  lambda m: f"{m[2]} {dict(zip('$฿£€', ('dollars', 'baht', 'pounds', 'euros')))[m[1]]}", text)
    text = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: _ordinal(int(m[1])), text)
    text = re.sub(r"(?<![\d,.])(1[89]\d\d|20\d\d)(?!\d|,\d|\.\d)", lambda m: english_year(int(m[1])), text)
    return text


def _ordinal(n: int) -> str:
    words = english_int(n).split()
    special = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
               "nine": "ninth", "twelve": "twelfth"}
    last = words[-1]
    words[-1] = special.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return " ".join(words)



# ---------------------------------------------------------------- symbols, units and letters said in Thai

LETTERS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                   "เอ บี ซี ดี อี เอฟ จี เอช ไอ เจ เค แอล เอ็ม เอ็น โอ พี คิว อาร์ เอส ที ยู วี ดับเบิลยู เอ็กซ์ วาย แซด".split()))
UNITS = [(r"km\s*/\s*h|kph", "กิโลเมตรต่อชั่วโมง"), (r"m\s*/\s*s", "เมตรต่อวินาที"), (r"ตร\.\s*กม\.", "ตารางกิโลเมตร"),
         (r"ตร\.\s*ม\.|m²|㎡", "ตารางเมตร"), (r"ลบ\.\s*ม\.|m³", "ลูกบาศก์เมตร"), (r"ก\.\s*ก\.|kg", "กิโลกรัม"),
         (r"ก\.\s*ม\.|km", "กิโลเมตร"), (r"cm", "เซนติเมตร"), (r"mm", "มิลลิเมตร"), (r"GB", "จิกะไบต์"),
         (r"MB", "เมกะไบต์"), (r"KB", "กิโลไบต์"), (r"TB", "เทราไบต์"), (r"GHz", "จิกะเฮิรตซ์"), (r"MHz", "เมกะเฮิรตซ์")]


def _extras(text: str) -> str:
    """Things a Thai sentence carries that the number and symbol rules do not read: ฯ, units, acronyms, fractions."""
    text = text.replace("ฯลฯ", " และอื่นๆ ").replace("ฯพณฯ", " พณ ท่าน ")
    text = re.sub(r"(?<=[฀-๿])ฯ", "", text)
    for pattern, said in UNITS:  # only straight after a number
        text = re.sub(rf"(?<=\d)\s*(?:{pattern})(?![A-Za-z])", f" {said} ", text)
    text = text.replace("²", " กำลังสอง ").replace("³", " กำลังสาม ")
    text = re.sub(r"(?<=\d)\s*/\s*(?=\d)", " ส่วน ", text)  # 1/2 (dates were already written out)
    text = re.sub(r"(?<=[฀-๿])\s*/\s*(?=[฀-๿])", " ต่อ ", text)  # คน/วัน
    text = text.replace("≥", " มากกว่าหรือเท่ากับ ").replace("≤", " น้อยกว่าหรือเท่ากับ ")
    text = re.sub(r"\s>\s", " มากกว่า ", text)
    text = re.sub(r"\s<\s", " น้อยกว่า ", text)
    text = re.sub(r"(?<![A-Za-z])[A-Z]{2,5}(?![A-Za-z])", lambda m: " " + " ".join(LETTERS[c] for c in m[0]) + " ", text)
    text = re.sub(r"[…—–]+", ", ", text)  # a pause, not a sound
    return text


def normalize(text: str) -> str:
    """One line of text as it is read aloud."""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"(?m)^\s*(?:[-*•]|#{1,6})\s+", "", text)  # markdown bullets and headings
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = text.translate(str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")).replace("เเ", "แ")
    text = "".join(c for c in text if unicodedata.category(c) not in ("So", "Cs", "Co") or c in "°฿")  # emoji
    thai = bool(THAI.search(text))
    text = _thai(text) if thai else _english(text)
    if thai:
        text = _extras(text)

    # phone numbers: 0x with 8 or 9 more digits, digit by digit
    text = re.sub(r"(?<!\d)0\d{1,2}[- ]?\d{3}[- ]?\d{3,4}(?!\d)", lambda m: f" {digits(m[0], thai)} ", text)
    # ranges: 10-20
    text = re.sub(r"(?<=\d)\s*[-–]\s*(?=\d)", "ถึง" if thai else " to ", text)
    text = re.sub(r"(?<![\w.])-(?=\d)", "ลบ" if thai else "minus ", text)
    symbols = (("%", "เปอร์เซ็นต์", "percent"), ("°C", "องศาเซลเซียส", "degrees Celsius"), ("°", "องศา", "degrees"),
               ("&", "และ", "and"), ("=", "เท่ากับ", "equals"), ("+", "บวก", "plus"), ("×", "คูณ", "times"),
               ("÷", "หาร", "divided by"), ("@", "แอท", "at"))
    for symbol, in_thai, in_english in symbols:
        text = text.replace(symbol, f"{in_thai}" if thai else f" {in_english} ")
    if thai:
        text = re.sub(NUMBER, lambda m: number(m[0], True), text)
        if "ๆ" in text:  # say the word twice
            words = word_tokenize(text, engine="newmm")
            text = "".join(maiyamok(words))
    else:
        text = re.sub(NUMBER, lambda m: f" {number(m[0], False)} ", text)
    text = re.sub(r"[\"“”‘’()\[\]{}<>«»*_#|~^\\/:;,]+" if thai else r"[\"“”()\[\]{}<>«»*_#|~^\\]+", " ", text)
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    return " ".join(text.split())


# ---------------------------------------------------------------- long text

def _pack(pieces: list[str], limit: int, joiner: str) -> list[str]:
    """Neighbouring pieces put together for as long as they fit."""
    out = []
    for piece in pieces:
        if out and len(out[-1]) + len(joiner) + len(piece) <= limit:
            out[-1] += joiner + piece
        else:
            out.append(piece)
    return out


def split_chunks(text: str) -> list[tuple[str, float]]:
    """Cut at line ends and sentence marks first, then at spaces, and inside a long Thai run at words."""
    chunks = []
    for line in text.splitlines():
        line = normalize(line)
        if not line:
            continue
        thai = bool(THAI.search(line))
        limit = MAX_CHARS[thai]
        sentences = [s.strip() for s in re.split(r"(?<=[.!?…。])\s+", line) if s.strip()]
        parts = []
        for sentence in sentences:
            pieces = []
            for piece in sentence.split():
                if len(piece) <= limit:
                    pieces.append(piece)
                elif thai:
                    pieces += _pack([w for w in word_tokenize(piece, engine="newmm") if w.strip()], limit, "")
                else:
                    pieces += [piece[i:i + limit] for i in range(0, len(piece), limit)]
            mine = _pack(pieces, limit, " ")
            parts += [(p, 0.12) for p in mine[:-1]] + [(mine[-1], 0.3)]  # a longer rest after a sentence
        parts[-1] = (parts[-1][0], 0.5)  # and after a line
        chunks += parts
    # nothing but punctuation cannot be spoken
    return [(c, p) for c, p in chunks if re.search(r"[A-Za-z฀-๿]", c)]
