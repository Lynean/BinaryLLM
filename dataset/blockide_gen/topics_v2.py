"""Wider topic list, input shapes and requirement twists for the second generation round (gen_tasks_openai.py --seeds v2)."""

TOPICS_V2 = [t.strip() for t in """
recipe scaling and ingredient amounts; calorie and nutrition totals; library book loans and late fees; hotel room booking rules;
airline seat rows and labels; parking garage fees; taxi fare rules; train timetable lookups; delivery route distances; package size and weight classes;
warehouse shelf locations; stock reorder levels; invoice line items; currency rounding; loan instalments and interest; savings growth step by step;
payroll hours and overtime; employee shift overlaps; meeting room conflicts; calendar day arithmetic without date libraries; clock angles and clock arithmetic; stopwatch lap times;
countdown and duration formatting; time zone offsets in minutes; school timetables; exam score curves; attendance records; voting and ballot counting;
ranked-choice elimination round; tournament brackets and pairings; league table points; chess square coordinates; chess piece move validity; tic-tac-toe board checks;
connect-four column drops; minesweeper neighbour counts; sudoku row or box validity; card hand ranking basics; dice roll scoring; word-guessing feedback marks;
hangman masking; crossword slot fitting; scrabble-like tile scores; bowling frame scores; darts countdown scores; maze step simulation;
snake game movement; elevator movement simulation; vending machine change; robot arm angle limits; drone battery budget; conveyor belt sorting;
thermostat hysteresis; debouncing button samples; edge detection in signals; peak finding in samples; moving median; outlier removal by threshold;
linear interpolation in a table; piecewise linear functions; step functions and tiers; histogram binning; quantile lookup; weighted averages;
ranking with ties; cumulative maximum and drawdown; longest streaks; gaps in sequences; missing numbers in ranges; compressing ranges like 1-3,5;
expanding range strings; version number comparison; natural sort keys; file path pieces and extensions; relative path resolution; log line parsing;
severity filtering of log entries; HTTP status grouping; simple header parsing; cookie string parsing; cache eviction order simulation; rate limiter windows;
retry backoff schedules; job queue priorities; dependency ordering of tasks; cycle detection in small graphs; connected components; tree depth from parent lists;
tree path to root; binary tree stored as a list; heap property checks; trie-like prefix grouping; union of group memberships; bipartite checks;
shortest weighted path on tiny graphs; grid path counting with obstacles; spiral and diagonal matrix order; submatrix sums; matrix row and column comparisons; game of life step;
image row flips and thresholds; pixel brightness adjustment; RGB and hex colour conversion; bounding boxes and overlaps; point in rectangle or circle; polygon perimeter;
line intersection basics; triangle classification; coordinate rounding and snapping; compass headings; speed and distance problems; unit price comparison;
DNA and RNA strings; codon splitting; chemical formula atom counts; molecule mass from a table; simple genetics ratios; population growth steps;
roman-style additive numerals; number to words for small numbers; words to number for small numbers; phone number formatting; postal code checks; licence plate patterns;
credit card style checksums; ISBN-style check digits; password strength rules; text masking for privacy; acronym building; title case with exceptions;
vowel and consonant patterns; repeated substring detection; string interleaving; string compression variants; column alignment in text tables; markdown heading levels;
markdown list parsing; bullet indentation levels; bracket depth analysis; quoted string splitting; escape sequence handling; simple query filters;
key path lookup in nested dicts; merging nested settings with defaults; diff between two dicts; record grouping and aggregation; joining two record lists by key; pivoting small tables;
column statistics in list-of-dict tables; sorting records by several keys; pagination by cursor; deduplicating records by key; set operations with counts; pair and triplet sums;
subarray with target sum; maximum subarray variants; stock buy and sell; jump reachability; house robber style choices; knapsack with tiny inputs;
partitioning lists by rule; stable reordering of elements; alternating high-low order; circular arrays; next greater element; rain water and histogram areas;
bit masks as feature flags; permission flags; bit counting and parity; packing small numbers into an int; gray code; binary string arithmetic;
digital root and digit products; perfect, abundant and deficient numbers; collatz-type sequences; pascal triangle rows; look-and-say steps; prime factor lists;
modular exponent and inverse by loop; number base digits; rational number comparison; polynomial evaluation and derivative; polynomial addition; small linear equations;
finite state machines for text; simple regular-language matchers; wildcard matching; simple command interpreter steps; stack machine instructions; undo and redo history;
bank transaction replay; event counting by window; playlist ordering rules; subtitle timing shifts; music note intervals; chord name building;
seat allocation by votes; water jug steps; traffic counting per lane; energy meter tariffs; rainfall and weather summaries; sensor calibration tables
""".replace("\n", " ").split(";")]

SHAPES = [
    "one string", "one list of ints", "one list of strings", "one integer", "two lists", "a list plus an int", "a string plus an int",
    "a dict with string keys", "a list of dicts", "a list of tuples", "a small 2D grid", "two strings", "three or more scalars", "a dict plus a key or list",
]

TWISTS = [
    "indices or positions are returned instead of the values", "ties are broken by an explicit rule stated in @desc",
    "negative numbers need different treatment", "the boundary case matters (strictly greater versus at least)",
    "only items that satisfy a condition are counted or kept", "the result combines two quantities in a tuple, list or dict",
    "invalid or empty input returns a stated default", "a running state is carried between items", "the original order must be preserved",
    "the input is processed from the end", "a limit or cap is applied at the end", "two conditions must hold at the same time",
    "every k-th item or every pair is handled specially", "the opposite of the usual choice is asked (smallest, last, non-matching, odd)",
    "a replacement or mapping is applied, not a removal", "adjacent items are compared", "an accumulated total resets on some event",
    "numbers are rounded or truncated by a stated rule", "upper and lower case are treated by a stated rule", "duplicates are treated by a stated rule",
]
WEIGHTS_V2 = {"easy": 25, "medium": 45, "hard": 30}
