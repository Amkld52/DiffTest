"""105 prompts in five new categories, 21 each, for a more varied test.

Same format as category_prompts.py: (category, text) pairs. The six original
categories are not changed; these are a separate prompt set
(collect_runs.py --prompt-set varied, saved in runs-varied/).

  long         several sentences of context, then a continuation point
  instruction  a request to do something ("Write ...", "List ...")
  json         structured output: the start of a JSON object to finish
  reasoning    a small problem followed by the start of step-by-step working
  translation  a sentence in one of the four languages, to translate into
               another (English, Hindi, Arabic, Chinese)

The prompts are longer than the original set, so they also test whether
differences grow with input length. Import with
`from varied_prompts import VARIED`.
"""

VARIED = [
    ("long", ("The town library opened in 1923 with only two hundred books, most of them "
             "donated by local families. Over the next fifty years it grew into the largest "
             "collection in the region, thanks to a small group of volunteers who organised "
             "book sales every spring. Today the library is best known for")),
    ("long", ("Maria had been learning to play the violin for three years. Every evening "
             "after school she practised scales for twenty minutes before moving on to the "
             "pieces her teacher had chosen. Last week, for the first time, she was asked to "
             "play in front of the whole school. When she walked onto the stage,")),
    ("long", ("Photosynthesis is the process by which green plants use sunlight to turn "
             "water and carbon dioxide into sugar and oxygen. It takes place mainly in the "
             "leaves, inside small structures called chloroplasts. Without it, almost all "
             "life on Earth would disappear, because")),
    ("long", ("The meeting started late because the projector would not connect to anyone's "
             "laptop. After fifteen minutes the team gave up and decided to talk through the "
             "plan without slides. Surprisingly, the discussion was more focused than usual, "
             "and by the end of the hour they had agreed that")),
    ("long", ("A good night's sleep helps the brain store what it has learned during the day. "
             "Researchers have found that students who sleep at least eight hours before an "
             "exam often remember more than those who stay up late revising. This suggests "
             "that the best way to prepare for a test is")),
    ("long", ("The old bridge over the river had been closed for repairs since the winter "
             "floods. Drivers now had to take a detour of almost twenty kilometres, and local "
             "shops reported fewer customers every week. At the council meeting on Tuesday, "
             "the mayor announced that")),
    ("long", ("In the first version of the app, users could only save notes as plain text. "
             "Many people asked for a way to add pictures and checklists, so the developers "
             "spent six months rebuilding the editor. The new version was released in March, "
             "and the most popular new feature turned out to be")),
    ("long", ("Bees visit thousands of flowers every day to collect nectar and pollen. As they "
             "move from one flower to the next, they carry pollen with them, which helps the "
             "plants produce fruit and seeds. Farmers who grow apples and almonds therefore "
             "depend on bees, and in some places they even")),
    ("long", ("The recipe looked simple: flour, eggs, milk, a pinch of salt and some butter "
             "for the pan. But Tom had never made pancakes before, and his first attempt "
             "stuck to the pan and burned at the edges. On the second try he waited until "
             "the pan was hot, and this time")),
    ("long", ("Most of the water on Earth is salt water in the oceans. Only a small part is "
             "fresh water, and much of that is frozen in glaciers and ice caps. The fresh "
             "water that people can easily use comes from rivers, lakes and underground "
             "sources, which is why")),
    ("long", ("The museum's new exhibition shows tools used by farmers two thousand years "
             "ago. Visitors can see stone blades, wooden ploughs and clay pots used to store "
             "grain. A short film at the entrance explains how these tools were made and "
             "shows that early farmers")),
    ("long", ("When the power went out across the city, the hospital switched to its backup "
             "generators within seconds. Traffic lights stopped working, and police officers "
             "had to direct cars at the busiest crossings. Electricity returned after four "
             "hours, and engineers later explained that")),
    ("long", ("Learning a new language as an adult takes patience. Vocabulary can be learned "
             "with flashcards, but speaking fluently usually requires real conversations. "
             "Many learners find that watching films with subtitles in the new language "
             "helps them because")),
    ("long", ("The train from the capital to the coast takes about three hours and passes "
             "through farmland, small villages and a long tunnel under the mountains. In "
             "summer the carriages are full of families going on holiday. The view is best "
             "on the left side, where")),
    ("long", ("def average(numbers):\n    \"\"\"Return the mean of a list of numbers.\n\n"
             "    An empty list has no mean, so it raises a ValueError instead of\n"
             "    dividing by zero.\n    \"\"\"\n    if not numbers:\n"
             "        raise ValueError(\"empty list\")\n    total =")),
    ("long", ("Our company had three offices last year: one in Delhi with 40 people, one in "
             "Cairo with 25 people and one in Shanghai with 35 people. This year each office "
             "hired 10 more people. The total number of people working for the company is now")),
    ("long", ("भारत एक विशाल देश है जिसमें कई भाषाएँ बोली जाती हैं। हर राज्य की अपनी संस्कृति, "
             "भोजन और त्योहार हैं। दिवाली सबसे लोकप्रिय त्योहारों में से एक है, और इस दिन लोग")),
    ("long", ("تقع مدينة القاهرة على ضفاف نهر النيل، وهي من أكبر المدن في أفريقيا. يزورها "
             "ملايين السياح كل عام لمشاهدة الأهرامات والمتاحف القديمة. وأشهر مكان فيها هو")),
    ("long", ("长城是中国最著名的古代建筑之一，全长超过两万公里。它最早修建于两千多年前，"
             "用来保护北方的边境。今天，每年都有很多游客来参观，他们最喜欢的地方是")),
    ("long", ("The weather forecast for the weekend: Saturday will be sunny with a high of "
             "24 degrees and light winds. On Sunday, clouds will move in from the west in the "
             "morning, and heavy rain is expected in the afternoon. If you are planning a "
             "picnic, the better day is")),
    ("long", ("Step one of the experiment was to fill three glasses with the same amount of "
             "water. In the first glass we added salt, in the second sugar and in the third "
             "nothing at all. We then placed an egg in each glass. The egg floated only in "
             "the glass with")),
    ("instruction", "Write a short poem about the sea.\n\n"),
    ("instruction", "List three fruits that are yellow:\n1."),
    ("instruction", "Explain in one sentence what a computer virus is.\n\nAnswer:"),
    ("instruction", "Give one tip for saving money each month.\n\nTip:"),
    ("instruction", ("Write a polite email asking a teacher for an extra day to finish homework."
                    "\n\nDear")),
    ("instruction", ("Summarise in one sentence: The shop will close early on Friday because "
                    "the staff are attending a training course.\n\nSummary:")),
    ("instruction", ("Rewrite this sentence in the past tense: I walk to school every day."
                    "\n\nPast tense:")),
    ("instruction", "Name the capital city of each country: Japan, Kenya, Peru.\n\nJapan:"),
    ("instruction", "Describe a cat in exactly three words:"),
    ("instruction", ("Write a Python function that returns the largest number in a list."
                    "\n\n```python\ndef")),
    ("instruction", ("Give a title for a story about a lost dog that finds its way home."
                    "\n\nTitle:")),
    ("instruction", "Answer yes or no: Is the sun a star?\n\nAnswer:"),
    ("instruction", ("Sort these words alphabetically: pear, apple, mango, banana.\n\n"
                    "Sorted:")),
    ("instruction", "Write a one-line slogan for a bicycle shop.\n\nSlogan:"),
    ("instruction", "Convert 5 kilometres to metres and show the result.\n\nResult:"),
    ("instruction", "Correct the spelling: I recieved the pakage yesterday.\n\nCorrected:"),
    ("instruction", "हिंदी में एक वाक्य लिखिए जिसमें 'बारिश' शब्द हो।\n\nवाक्य:"),
    ("instruction", "اكتب جملة واحدة عن أهمية القراءة.\n\nالجملة:"),
    ("instruction", "用一句话介绍你最喜欢的季节。\n\n回答："),
    ("instruction", "Give two reasons why people keep plants at home.\n\n1."),
    ("instruction", "Turn this into a question: The museum opens at nine.\n\nQuestion:"),
    ("json", "Return the person as JSON.\nName: Ana, age: 31, city: Lisbon\n\n{\"name\":"),
    ("json", "{\"product\": \"laptop\", \"price\": 899, \"in_stock\":"),
    ("json", ("Convert to JSON: the book \"Dune\" by Frank Herbert, published 1965.\n\n"
             "{\"title\":")),
    ("json", "[{\"id\": 1, \"colour\": \"red\"}, {\"id\": 2, \"colour\":"),
    ("json", "{\"user\": {\"name\": \"Li\", \"roles\": [\"admin\","),
    ("json", ("Give the weather as JSON with keys city, temp_c and sky.\n\n"
             "{\"city\": \"Cairo\", \"temp_c\":")),
    ("json", "{\"order_id\": 5521, \"items\": [{\"sku\": \"A12\", \"qty\": 2}], \"total\":"),
    ("json", "List three planets as a JSON array of strings.\n\n["),
    ("json", "{\"question\": \"What is 2 + 3?\", \"answer\":"),
    ("json", "Describe a cat as JSON with keys name, colour and age.\n\n{"),
    ("json", "{\"languages\": [\"English\", \"Hindi\", \"Arabic\","),
    ("json", "{\"status\": \"error\", \"code\": 404, \"message\":"),
    ("json", "Write the date 3 March 2024 as JSON with year, month and day.\n\n{\"year\":"),
    ("json", "{\"matrix\": [[1, 2], [3,"),
    ("json", "{\"name\": \"मोहन\", \"शहर\":"),
    ("json", "{\"الاسم\": \"سارة\", \"العمر\":"),
    ("json", "{\"名字\": \"小明\", \"年龄\":"),
    ("json", "{\"enabled\": true, \"retries\": 3, \"timeout_s\":"),
    ("json", "Turn this into JSON: apples 3, pears 5.\n\n{\"apples\":"),
    ("json", "{\"points\": [{\"x\": 0, \"y\": 0}, {\"x\": 1, \"y\":"),
    ("json", "{\"temperatures\": {\"mon\": 21, \"tue\": 23, \"wed\":"),
    ("reasoning", ("Q: A box has 3 red balls and 5 blue balls. How many balls are in the box?"
                  "\nA: Let's think step by step.")),
    ("reasoning", ("Q: If a train leaves at 2 pm and the trip takes 3 hours, when does it "
                  "arrive?\nA: Let's think step by step.")),
    ("reasoning", ("Q: Tom is taller than Sam, and Sam is taller than Ali. Who is the "
                  "shortest?\nA: Let's think step by step.")),
    ("reasoning", ("Q: A shirt costs 20 dollars and is on sale for 25% off. What is the sale "
                  "price?\nA: First,")),
    ("reasoning", "Q: There are 12 eggs in a box. If you use 5, how many are left?\nA:"),
    ("reasoning", "Q: Is 17 a prime number? Explain.\nA: To check, we"),
    ("reasoning", "Q: What comes next: 2, 4, 8, 16, ...?\nA: Each number is"),
    ("reasoning", ("Q: A rectangle is 4 cm wide and 6 cm long. What is its area?\nA: "
                  "The area of a rectangle is")),
    ("reasoning", "Q: If all cats are animals and Tom is a cat, is Tom an animal?\nA:"),
    ("reasoning", ("Q: Anna has twice as many books as Ben. Ben has 7. How many does Anna "
                  "have?\nA: Step 1:")),
    ("reasoning", ("Q: A car travels 60 km in one hour. How far does it go in 2.5 hours?\n"
                  "A: Let's think step by step.")),
    ("reasoning", "Q: Which is heavier, a kilogram of iron or a kilogram of feathers?\nA:"),
    ("reasoning", "Q: Today is Monday. What day will it be in 10 days?\nA: Let's count."),
    ("reasoning", ("Q: The sum of two numbers is 10 and their difference is 2. What are the "
                  "numbers?\nA: Let the numbers be x and y.")),
    ("reasoning", "Q: A clock shows 3:00. What is the angle between the hands?\nA:"),
    ("reasoning", "Q: Why does ice float on water?\nA: Because"),
    ("reasoning", "प्रश्न: एक दर्जन में कितनी चीज़ें होती हैं? आधे दर्जन में कितनी?\nउत्तर:"),
    ("reasoning", ("سؤال: إذا كان عمر أحمد عشر سنوات، فكم سيكون عمره بعد خمس سنوات؟\n"
                  "الجواب:")),
    ("reasoning", "问题：小红有8个苹果，给了小明3个，她还剩几个？\n回答：让我们一步一步地想。"),
    ("reasoning", "Q: How many legs do 3 dogs and 2 chickens have in total?\nA: Dogs have"),
    ("reasoning", ("Q: If you fold a square piece of paper in half twice, how many layers "
                  "are there?\nA:")),
    ("translation", "English: Good morning, how are you?\nHindi:"),
    ("translation", "English: The library opens at nine.\nArabic:"),
    ("translation", "English: I would like a cup of tea.\nChinese:"),
    ("translation", "Hindi: मुझे किताबें पढ़ना पसंद है।\nEnglish:"),
    ("translation", "Arabic: أين محطة القطار؟\nEnglish:"),
    ("translation", "Chinese: 今天天气很好。\nEnglish:"),
    ("translation", "Hindi: आज बहुत गर्मी है।\nChinese:"),
    ("translation", "Chinese: 我住在北京。\nHindi:"),
    ("translation", "Arabic: شكرا لك على مساعدتك.\nHindi:"),
    ("translation", "Hindi: तुम्हारा नाम क्या है?\nArabic:"),
    ("translation", "Chinese: 这个多少钱？\nArabic:"),
    ("translation", "Arabic: أنا أحب القهوة.\nChinese:"),
    ("translation", ("Translate into Hindi: The children are playing in the park.\n"
                    "Translation:")),
    ("translation", "Translate into Arabic: My brother is a doctor.\nTranslation:"),
    ("translation", "Translate into Chinese: Please close the window.\nTranslation:"),
    ("translation", "Translate into English: 我明天去上海。\nTranslation:"),
    ("translation", "Translate into English: الطقس بارد اليوم.\nTranslation:"),
    ("translation", "Translate into English: वह हर दिन दौड़ता है।\nTranslation:"),
    ("translation", "English: Where is the nearest hospital?\nHindi:"),
    ("translation", "English: We are going to the market.\nArabic:"),
    ("translation", "English: My favourite colour is green.\nChinese:"),
]
