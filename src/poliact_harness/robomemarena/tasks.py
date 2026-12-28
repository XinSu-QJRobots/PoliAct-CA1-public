"""Public task registry. No evaluator imports or scene descriptions are needed."""
from __future__ import annotations

import re

TRAIN_SEEDS = tuple(range(100, 150))
HOLDOUT_TEST_SEEDS = tuple(range(50, 100))
TRAIN_DOMAIN = "robomemarena_train"
ACTION_SPACES = ("ee_pose", "osc_delta")

# The prompt strings are verbatim from eval_common.TASK_PROMPTS.
_TASKS = (
    ("T01_CookiesTomatoBasket", "sequence",
     "Pick and place cookies into the basket, then pick and place tomato sauce into the same basket."),
    ("T02_ButterPopcornBasket", "sequence",
     "Pick and place butter into the basket, then pick and place popcorn into the same basket."),
    ("T03_CreamChocolateBasket", "sequence",
     "Pick and place cream into the basket, then pick and place chocolate into the same basket."),
    ("T04_ButterNonEmptyDrawer", "occlusion",
     "Open and close each drawer to check it, in this order: top, middle, bottom. Put butter into the drawer that already contains an object."),
    ("T05_ButterEmptyDrawer", "occlusion",
     "Open and close each drawer to check it, in this order: top, middle, bottom. Put butter into the empty drawer."),
    ("T06_PourSauceCookiesTwice", "counting",
     "Pour tomato sauce over cookies twice and place the sauce bottle into the bowl drainer."),
    ("T07_PourSauceFrypanTwice", "counting",
     "Pour tomato sauce over the frypan twice and place the sauce bottle into the bowl drainer."),
    ("T08_ChocolateFrypanPourSauceTwice", "counting",
     "Pick and place chocolate into the frypan, pour tomato sauce over it twice, then place the sauce bottle into the bowl drainer."),
    ("T09_ButterFrypanPourSauceTwice", "counting",
     "Put butter into the frypan, pour tomato sauce over it twice, then place the sauce bottle into the bowl drainer."),
    ("T10_PourWineMugTwice", "counting",
     "Pour wine into the mug twice."),
    ("T11_CookiesTopButterMiddle", "occlusion",
     "Put cookies into the top drawer, then put butter into the middle drawer."),
    ("T12_CookiesChocolateMiddleDrawer", "occlusion",
     "Put cookies into the middle drawer and then put chocolate into the same drawer."),
    ("T13_CookiesButterMiddleDrawer", "occlusion",
     "Put cookies into the middle drawer and then put butter into the same drawer."),
    ("T14_CookiesChocolateDrawers", "occlusion",
     "Put cookies into the top drawer and put chocolate into another drawer."),
    ("T15_ButterFrypanPourMilkTwice", "counting",
     "Pick and place butter into the frypan, then pour milk over it twice."),
    ("T16_PourMilkMugTwice", "counting",
     "Pick milk from the table, pour it into the mug twice, then place the milk container into the bowl drainer."),
    ("T17_ButterChocolateMiddleDrawer", "occlusion",
     "Put butter into the middle drawer and then put chocolate into the same drawer."),
    ("T18_ChocolateButterCabinet", "transfer",
     "Pick and place chocolate and butter from cabinet1 to cabinet2, respectively."),
    ("T19_SauceMilkJuiceCabinet", "transfer",
     "Pick and place tomato sauce, milk, and orange juice from cabinet1 to cabinet2, in that order."),
    ("T20_CookiesChocolateMicrowave", "occlusion",
     "Put cookies into the microwave and then put chocolate into the location where the cookies were placed."),
    ("T21_ButterChocolateMicrowave", "occlusion",
     "Put butter into the microwave and then put chocolate into the location where the butter was placed."),
    ("T22_PourSauceCookiesMicrowave", "sequence",
     "Pour tomato sauce over cookies twice, then put the cookies into the microwave."),
    ("T23_CreamPopcornMicrowave", "occlusion",
     "Put cream into the microwave and then put popcorn into the location where the cream was placed."),
    ("T24_CookiesPopcornMicrowave", "occlusion",
     "Put cookies into the microwave and then put popcorn into the location where the cookies were placed."),
    ("T25_ButterCreamPlate", "transfer",
     "First pick and place butter from plate1 to plate2, then pick and place cream from plate1 to plate2."),
    ("T26_ChocolateCreamPlate", "transfer",
     "Pick and place chocolate and cream from plate1 to plate2, respectively."),
)

TASK_METADATA = {
    slug: dict(task_id=i, task_key=f"task{i}", suite=suite, prompt=prompt,
               counting_pour=i in {6, 7, 8, 9, 10, 15, 16, 22}, max_steps=2500, num_steps_wait=10)
    for i, (slug, suite, prompt) in enumerate(_TASKS, 1)
}
SUITES = {
    "pilot4": tuple(slug for slug, meta in TASK_METADATA.items() if meta["task_id"] in (1, 4, 7, 25)),
    **{suite: tuple(slug for slug, meta in TASK_METADATA.items() if meta["suite"] == suite)
       for suite in ("transfer", "occlusion", "counting", "sequence")},
    "all": tuple(TASK_METADATA),
}


def assert_train_seed(seed: int) -> int:
    seed = int(seed)
    if seed < 100:
        raise PermissionError("RoboMemArena training requires a seed >= 100")
    return seed


def _normalize(prompt: str) -> str:
    return re.sub(r"[\W_]+", "", prompt.casefold())


def resolve_task_by_prompt(prompt: str) -> str:
    key = _normalize(prompt)
    matches = [slug for slug, meta in TASK_METADATA.items() if _normalize(meta["prompt"]) == key]
    if len(matches) != 1:
        raise KeyError(f"Unknown or ambiguous RoboMemArena prompt: {prompt!r}")
    return matches[0]
