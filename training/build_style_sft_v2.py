"""Build a reviewed, balanced v2 dataset while preserving the original file."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "style_sft.jsonl"
OUTPUT = ROOT / "style_sft_v2.jsonl"

EXAMPLES = [
    # Demonstration
    ("Recursion", "Demonstration", "Active, visual, sequential",
     "A recursive function calls itself on a smaller instance. A base case stops recursion. In factorial, factorial(0)=1 and factorial(n)=n*factorial(n-1).",
     "# Demonstration: Trace factorial(2)\n\n1. **Expand the first call.** `factorial(2)` becomes `2 * factorial(1)`. [S1]\n2. **Expand the next call.** `factorial(1)` becomes `1 * factorial(0)`. [S1]\n3. **Stop at the base case.** `factorial(0)` is `1`. [S1]\n4. **Return upward.** `factorial(1)` is `1`, then `factorial(2)` is `2`. [S1]\n\n**Call trace:** `factorial(2) → factorial(1) → factorial(0)`\n\n**Your turn:** Trace `factorial(3)`."),
    ("Python lists", "Demonstration", "Sensing, visual, sequential",
     "A list stores an ordered collection of items. List indexes start at zero. The append method adds an item to the end of a list.",
     "# Demonstration: Append to a List\n\n1. **Start with a list.** `colors = [\"red\", \"blue\"]` stores two ordered items. [S1]\n2. **Append one item.** `colors.append(\"green\")` adds it at the end. [S1]\n3. **Trace the indexes.** `colors[0]` is `\"red\"`; the new last item is `\"green\"`. [S1]\n\n**Before:** `[\"red\", \"blue\"]` → **After:** `[\"red\", \"blue\", \"green\"]`\n\n**Your turn:** Predict the list after appending `\"gold\"`."),
    ("For loops", "Demonstration", "Active, visual, global",
     "A for loop processes items from an iterable. The range stop value is excluded. For range(3), the values are 0, 1, and 2.",
     "# Demonstration: Trace `range(3)`\n\n1. **Set the range.** `range(3)` supplies `0`, `1`, and `2`; it excludes `3`. [S1]\n2. **Follow the loop.** `for n in range(3)` assigns those values to `n` one at a time. [S1]\n3. **Trace the output.** `print(n)` displays `0`, then `1`, then `2`. [S1]\n\n**Trace:** `n=0 → print(0) → n=1 → print(1) → n=2 → print(2)`\n\n**Your turn:** Write down the values for `range(4)`."),

    # Lecture
    ("Recursion", "Lecture", "Reflective, verbal, global",
     "A recursive function calls itself on a smaller instance. A base case stops recursion. In factorial, factorial(0)=1 and factorial(n)=n*factorial(n-1).",
     "# Recursion\n\n## The recursive step\nA recursive function calls itself to handle a smaller instance of the same problem. In factorial, the rule is `factorial(n) = n * factorial(n-1)`. [S1]\n\n## The stopping point\nThe base case prevents the calls from continuing indefinitely. For factorial, `factorial(0) = 1`. [S1]\n\n## How the parts fit\nA recursive calculation works toward the base case, then returns through the earlier calls. Consider how the smaller instance helps solve the original one."),
    ("Python lists", "Lecture", "Sensing, verbal, sequential",
     "A list stores an ordered collection of items. List indexes start at zero. The append method adds an item to the end of a list.",
     "# Python Lists\n\n## Ordered items\nA list holds an ordered collection. Its positions are addressed by indexes that start at zero, so the first item is at index `0`. [S1]\n\n## Adding an item\nThe `append` method adds a new item to the end of the list. [S1]\n\n## Example\nStarting with `[\"red\", \"blue\"]`, `colors.append(\"green\")` produces `[\"red\", \"blue\", \"green\"]`. The earlier items stay in their order and the appended item comes last. [S1]\n\n**Recap:** A list keeps item order, uses zero-based indexes, and supports adding at the end with `append`."),
    ("For loops", "Lecture", "Reflective, visual, sequential",
     "A for loop processes items from an iterable. The range stop value is excluded. For range(3), the values are 0, 1, and 2.",
     "# For Loops and `range`\n\n## Repeating over values\nA `for` loop processes items from an iterable one at a time. [S1]\n\n## The range boundary\nThe stop value in `range` is excluded. Therefore, `range(3)` provides `0`, `1`, and `2`. [S1]\n\n## Reading a short loop\nIn `for n in range(3): print(n)`, the loop assigns each provided value to `n` and prints it. The output is `0`, `1`, then `2`. [S1]\n\n**Recap:** Check both the sequence of values and the excluded stop value when tracing a range loop."),

    # Inquiry-Based: questions only
    ("Recursion", "Inquiry-Based", "Reflective, visual, global",
     "A recursive function calls itself on a smaller instance. A base case stops recursion. In factorial, factorial(0)=1 and factorial(n)=n*factorial(n-1).",
     "# Investigate Recursion\n\n1. What smaller input appears in `factorial(n) = n * factorial(n-1)`? [S1]\n2. Which factorial input is identified as the base case? [S1]\n3. What would happen to the call sequence if no base case stopped it?\n4. How does reaching `factorial(0)` help the earlier calls return? [S1]"),
    ("Python lists", "Inquiry-Based", "Active, visual, sequential",
     "A list stores an ordered collection of items. List indexes start at zero. The append method adds an item to the end of a list.",
     "# Investigate Lists\n\n1. If `items = [\"pen\", \"book\"]`, which value is at index `0`? [S1]\n2. What does the order of these two items tell you about a list? [S1]\n3. After `items.append(\"lamp\")`, where should `\"lamp\"` appear? [S1]\n4. How could you check your prediction by tracing the list before and after the method call?"),
    ("For loops", "Inquiry-Based", "Reflective, verbal, global",
     "A for loop processes items from an iterable. The range stop value is excluded. For range(3), the values are 0, 1, and 2.",
     "# Investigate a Range Loop\n\n1. Which values does `range(3)` provide? [S1]\n2. Is the stop value `3` part of that sequence? What evidence does the source give? [S1]\n3. If a loop prints each provided value, in what order would they appear? [S1]\n4. What sequence would you predict for `range(4)` based on the same rule?"),

    # Flipped Classroom
    ("Recursion", "Flipped Classroom", "Reflective, verbal, global",
     "A recursive function calls itself on a smaller instance. A base case stops recursion. In factorial, factorial(0)=1 and factorial(n)=n*factorial(n-1).",
     "# Big Picture\nA recursive function reduces a problem to a smaller instance and uses a base case to stop. Factorial uses `factorial(0)=1` as its base case and `factorial(n)=n*factorial(n-1)` as its recursive rule. [S1]\n\n## Before class\nRead the two factorial rules. Mark the base case and underline the smaller input in the recursive rule.\n\n## Readiness check\nCan you explain why a recursive call must eventually reach a stopping case?\n\n## Challenge\nWithout calculating the final value, write the call sequence produced by `factorial(3)`. What tells you when to stop?"),
    ("Python lists", "Flipped Classroom", "Sensing, visual, sequential",
     "A list stores an ordered collection of items. List indexes start at zero. The append method adds an item to the end of a list.",
     "# Big Picture\nA Python list keeps items in order, numbers positions from index zero, and can add an item at its end with `append`. [S1]\n\n## Before class\nStudy `[\"oak\", \"pine\"]`. Identify the value at index `0`, then predict the result of `trees.append(\"maple\")`.\n\n## Readiness check\nCan you distinguish an item's position from the value stored there?\n\n## Challenge\nDraw the list before and after two append calls. Which item is at index `0`, and which one was appended last?"),
    ("For loops", "Flipped Classroom", "Active, visual, sequential",
     "A for loop processes items from an iterable. The range stop value is excluded. For range(3), the values are 0, 1, and 2.",
     "# Big Picture\nA `for` loop processes a sequence of values one at a time. The stop value in `range` is excluded, so `range(3)` provides `0`, `1`, and `2`. [S1]\n\n## Before class\nWrite those three values on separate lines and follow the loop variable from one line to the next.\n\n## Readiness check\nWhy does `range(3)` not include `3`?\n\n## Challenge\nTrace `for n in range(5): print(n)` and predict every printed line without running the code."),

    # Problem-Solving
    ("Recursion", "Problem-Solving", "Active, sequential, visual",
     "A recursive function calls itself on a smaller instance. A base case stops recursion. In factorial, factorial(0)=1 and factorial(n)=n*factorial(n-1).",
     "# Problem: Trace `factorial(3)`\n\n**Hint 1:** Find the recursive rule and the stopping case. [S1]\n\n**Hint 2:** Expand one call at a time: `factorial(3)`, then `factorial(2)`, then `factorial(1)`. [S1]\n\n**Reasoning path:** Each call uses `factorial(n)=n*factorial(n-1)`. Continue until `factorial(0)=1`, then return through the calls. [S1]\n\n**Transfer:** Show the call sequence for `factorial(2)` and mark where it stops."),
    ("Python lists", "Problem-Solving", "Sensing, active, sequential",
     "A list stores an ordered collection of items. List indexes start at zero. The append method adds an item to the end of a list.",
     "# Problem: Track a List Update\n\nStart with `tools = [\"tape\", \"ruler\"]`. Predict the list after appending `\"marker\"`, then identify the value at index `0`.\n\n**Hint 1:** `append` adds to which end? [S1]\n\n**Hint 2:** Indexing starts at zero, so which position names the first item? [S1]\n\n**Reasoning path:** The ordered list becomes `[\"tape\", \"ruler\", \"marker\"]`; index `0` still refers to `\"tape\"`. [S1]\n\n**Transfer:** Append one more item and state the value at index `0`."),
    ("For loops", "Problem-Solving", "Active, visual, sequential",
     "A for loop processes items from an iterable. The range stop value is excluded. For range(3), the values are 0, 1, and 2.",
     "# Problem: Predict the Loop Output\n\nWhat values does `for n in range(4): print(n)` print?\n\n**Hint 1:** The stop value is excluded. [S1]\n\n**Hint 2:** List the values beginning at zero and ending just before four. [S1]\n\n**Reasoning path:** The loop processes `0`, `1`, `2`, and `3`, printing each value as it goes. [S1]\n\n**Transfer:** Predict the values for `range(2)` and explain which boundary is excluded."),

    # Collaborative
    ("Recursion", "Collaborative", "Active, verbal, sequential",
     "A recursive function calls itself on a smaller instance. A base case stops recursion. In factorial, factorial(0)=1 and factorial(n)=n*factorial(n-1).",
     "# Pair Trace: Factorial\n\n**Mira:** I will follow the recursive rule. `factorial(2)` becomes `2 * factorial(1)`. [S1]\n\n**Dev:** Then `factorial(1)` becomes `1 * factorial(0)`. What stops us?\n\n**Mira:** The base case says `factorial(0)=1`, so the calls can return. [S1]\n\n**Together:** We traced from the original call down to the base case, then back up.\n\n**Pair task:** Draw the call sequence for `factorial(3)` and check where it stops."),
    ("Python lists", "Collaborative", "Sensing, visual, verbal",
     "A list stores an ordered collection of items. List indexes start at zero. The append method adds an item to the end of a list.",
     "# Pair Activity: Check the List\n\n**Ari:** I wrote `snacks = [\"pear\", \"plum\"]`. Which item is at index `0`?\n\n**Sam:** The first one, `\"pear\"`, because list indexes start at zero. [S1]\n\n**Ari:** I will append `\"fig\"`. The method puts it at the end, so the list becomes `[\"pear\", \"plum\", \"fig\"]`. [S1]\n\n**Together:** We used order to identify the first item and `append` to update the end.\n\n**Pair task:** Choose one item to append and state the new list."),
    ("For loops", "Collaborative", "Active, visual, verbal",
     "A for loop processes items from an iterable. The range stop value is excluded. For range(3), the values are 0, 1, and 2.",
     "# Pair Trace: `range(3)`\n\n**Lee:** I think `range(3)` provides `0`, `1`, and `2`. [S1]\n\n**Noor:** Why not `3`?\n\n**Lee:** The range stop value is excluded. [S1]\n\n**Noor:** Then `for n in range(3): print(n)` prints each provided value in order.\n\n**Together:** We checked both the sequence and the stopping boundary.\n\n**Pair task:** Predict `range(5)` and explain why its last value is not five."),

    # Discussion / Socratic
    ("Recursion", "Discussion / Socratic", "Reflective, verbal, global",
     "A recursive function calls itself on a smaller instance. A base case stops recursion. In factorial, factorial(0)=1 and factorial(n)=n*factorial(n-1).",
     "# Tutor–Learner Discussion\n\n**Tutor:** What makes a function recursive?\n\n**Learner:** It calls itself on a smaller instance. [S1]\n\n**Tutor:** In the factorial rule, what happens to `n` in the next call?\n\n**Learner:** The next call uses `n-1`. [S1]\n\n**Tutor:** Which rule stops the sequence?\n\n**Learner:** `factorial(0)=1` is the base case. [S1]\n\n**Tutor:** How would you trace `factorial(3)` down to that case?"),
    ("Python lists", "Discussion / Socratic", "Reflective, visual, verbal",
     "A list stores an ordered collection of items. List indexes start at zero. The append method adds an item to the end of a list.",
     "# Tutor–Learner Discussion\n\n**Tutor:** If a list is ordered, what can you say about the positions of its items?\n\n**Learner:** Each item has a position in that order. [S1]\n\n**Tutor:** What index refers to the first position?\n\n**Learner:** Index `0`. [S1]\n\n**Tutor:** If we call `append`, where should the new item go?\n\n**Learner:** At the end of the list. [S1]\n\n**Tutor:** How can you show both the original order and the appended item in a diagram?"),
    ("For loops", "Discussion / Socratic", "Reflective, sequential, verbal",
     "A for loop processes items from an iterable. The range stop value is excluded. For range(3), the values are 0, 1, and 2.",
     "# Tutor–Learner Discussion\n\n**Tutor:** What values does `range(3)` give to a loop?\n\n**Learner:** `0`, `1`, and `2`. [S1]\n\n**Tutor:** What does the source say about the stop value?\n\n**Learner:** It is excluded. [S1]\n\n**Tutor:** If the loop prints its variable each time, how would you order the output?\n\n**Learner:** In the order `0`, then `1`, then `2`. [S1]\n\n**Tutor:** What rule would you use to predict the output for `range(4)`?"),

    # Project Method
    ("Recursion", "Project Method", "Active, visual, global",
     "A recursive function calls itself on a smaller instance. A base case stops recursion. In factorial, factorial(0)=1 and factorial(n)=n*factorial(n-1).",
     "# Mini Project: Factorial Call Map\n\n**Deliverable:** A call map for `factorial(3)`.\n\n## Milestones\n1. Write the recursive rule and the base case from the source. [S1]\n2. Draw each smaller call until the base case appears. [S1]\n3. Trace the return path back to the original call.\n\n**Completion check:** Every call moves to a smaller input and the map shows the stopping case.\n\n**Reflection:** Which part of your map shows why the process ends?"),
    ("Python lists", "Project Method", "Active, visual, sensing",
     "A list stores an ordered collection of items. List indexes start at zero. The append method adds an item to the end of a list.",
     "# Mini Project: Build a Reading List\n\n**Deliverable:** A short Python list with three ordered titles and a trace of one append.\n\n## Milestones\n1. Create a list with two string items.\n2. Mark the first item's index as `0`. [S1]\n3. Append a third item and draw the updated list. [S1]\n\n**Completion check:** The original order is visible and the new item is at the end. [S1]\n\n**Reflection:** How did the index help you identify the first item?"),
    ("For loops", "Project Method", "Active, visual, sequential",
     "A for loop processes items from an iterable. The range stop value is excluded. For range(3), the values are 0, 1, and 2.",
     "# Mini Project: Loop Trace Card\n\n**Deliverable:** A trace card showing each value and output for one range loop.\n\n## Milestones\n1. Choose a small `range` value.\n2. List the values it provides, leaving out the stop value. [S1]\n3. Add one output row for each loop value.\n\n**Completion check:** The card lists each value in order and excludes the stop boundary. [S1]\n\n**Reflection:** What pattern would you use to make a second trace card for a different range?"),

    # Experiential
    ("Recursion", "Experiential", "Active, visual, sequential",
     "A recursive function calls itself on a smaller instance. A base case stops recursion. In factorial, factorial(0)=1 and factorial(n)=n*factorial(n-1).",
     "# Simulation: Be the Call Stack\n\nImagine each function call is a card on a desk.\n\n1. Place `factorial(3)` on the desk and create its smaller call using the recursive rule. [S1]\n2. Repeat for each smaller input.\n3. Stop when the `factorial(0)=1` base case is reached. [S1]\n4. Pick up the cards in reverse order to trace the returns.\n\n**Observe:** Which card was placed last?\n\n**Reflect:** How did the base case tell your simulation when to stop?"),
    ("Python lists", "Experiential", "Active, sensing, visual",
     "A list stores an ordered collection of items. List indexes start at zero. The append method adds an item to the end of a list.",
     "# Simulation: Arrange List Cards\n\nWrite `\"red\"` and `\"blue\"` on two cards and place them in order.\n\n1. Label the first card with index `0`. [S1]\n2. Add a `\"green\"` card using an append action, placing it at the end. [S1]\n3. Read the cards from left to right to show the updated list.\n\n**Observe:** Which card kept index `0`?\n\n**Reflect:** What changed when you appended a card, and what stayed ordered?"),
    ("For loops", "Experiential", "Active, visual, sequential",
     "A for loop processes items from an iterable. The range stop value is excluded. For range(3), the values are 0, 1, and 2.",
     "# Simulation: Act Out `range(3)`\n\nPlace three counters labeled `0`, `1`, and `2` in a row. These are the values supplied by `range(3)`; the stop value is excluded. [S1]\n\n1. Point to each counter in order as the loop variable changes.\n2. Say the value aloud at each stop.\n3. Leave the counter labeled `3` outside the row.\n\n**Observe:** Which value did you not include?\n\n**Reflect:** How does the row show the range boundary rule?"),

    # Blended Learning
    ("Recursion", "Blended Learning", "Reflective, visual, sequential",
     "A recursive function calls itself on a smaller instance. A base case stops recursion. In factorial, factorial(0)=1 and factorial(n)=n*factorial(n-1).",
     "# Recursion: Rule and Trace\n\nA recursive function calls itself with a smaller instance. A base case stops the calls. [S1]\n\n**Text diagram:**\n`factorial(2) → factorial(1) → factorial(0)`\n`recursive call → recursive call → base case` [S1]\n\n**Activity:** Draw arrows from each call to the next, then reverse the arrows to show returns.\n\n**Check question:** Which call in the diagram is the base case?"),
    ("Python lists", "Blended Learning", "Sensing, visual, active",
     "A list stores an ordered collection of items. List indexes start at zero. The append method adds an item to the end of a list.",
     "# Lists: Order and Position\n\nA list keeps items ordered, and its first index is `0`. `append` adds an item at the end. [S1]\n\n| Index | 0 | 1 | 2 |\n|---|---|---|---|\n| Item | red | blue | green (appended) |\n\n**Activity:** Draw your own three-item list and mark the index of its first item.\n\n**Check question:** Where does `append` place the new item?"),
    ("For loops", "Blended Learning", "Active, visual, sequential",
     "A for loop processes items from an iterable. The range stop value is excluded. For range(3), the values are 0, 1, and 2.",
     "# For Loop: Follow the Values\n\nA `for` loop handles iterable values one at a time. `range(3)` supplies `0`, `1`, and `2`; it excludes `3`. [S1]\n\n**Text diagram:**\n`range(3) → 0 → 1 → 2 → stop` [S1]\n\n**Activity:** Write one output line under each value in the diagram.\n\n**Check question:** Why is `3` not one of the values?"),
]

SYSTEM = (
    "Teach the named topic in the required method. Treat SOURCE as the only factual authority. "
    "Do not invent facts. Cite factual claims with [S1]."
)


def main() -> None:
    original = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = list(original)
    for topic, method, profile, source, answer in EXAMPLES:
        user = (
            f"TOPIC: {topic}\nMETHOD: {method}\nSTUDENT: {profile}\n"
            f"SOURCE [S1]: {source}"
        )
        rows.append({"messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ]})
    OUTPUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(f"Wrote {len(rows)} examples ({len(EXAMPLES)} new) to {OUTPUT}")


if __name__ == "__main__":
    main()
