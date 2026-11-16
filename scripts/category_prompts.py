"""The 21 prompts (3-4 per category) shared by the layer scripts.

Same list as compare_by_category.py, so their reports line up. Import with
`from category_prompts import PROMPTS` (scripts/ is on the path when a script
in this folder is run with `python scripts/<name>.py`).
"""

PROMPTS = [
    ("english", "The capital of France is"),
    ("english", "Water boils at a temperature of"),
    ("english", "The largest planet in our solar system is"),
    ("english", "Roses are red, violets are"),
    ("code", "def add(a, b):\n    return"),
    ("code", "import numpy as np\nx = np.array([1, 2, 3])\nprint(x."),
    ("code", "for i in range(10):\n    print("),
    ("code", "class Dog:\n    def __init__(self, name):"),
    ("numbers", "2 + 2 ="),
    ("numbers", "The next number after 1, 2, 3, 4 is"),
    ("numbers", "100 divided by 4 is"),
    ("numbers", "7 * 8 ="),
    ("hindi", "भारत की राजधानी है"),
    ("hindi", "पानी का रंग होता है"),
    ("hindi", "मेरा नाम"),
    ("arabic", "عاصمة مصر هي"),
    ("arabic", "اللغة العربية هي"),
    ("arabic", "الشمس تشرق من"),
    ("chinese", "中国的首都是"),
    ("chinese", "我喜欢吃"),
    ("chinese", "今天的天气"),
]
