"""A simulated streaming catalogue whose users have tastes we know.

Public interaction datasets can't tell you what a user *would* have clicked on a slate you never
showed them, so they can't run an A/B test. A simulated world can: every user and item has a hidden
taste vector, item popularity follows a long tail, and a click model with position bias decides what
gets clicked. Offline metrics are computed on logged history, exactly as on real data; the online
test asks the world.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GENRES = [
    "drama", "comedy", "thriller", "documentary", "sci-fi", "romance",
    "animation", "horror", "crime", "fantasy", "music", "sport",
]  # fmt: skip


@dataclass
class World:
    user_taste: np.ndarray  # (n_users, d) long-run taste
    user_genres: list[np.ndarray]  # the one to three genres each user likes
    centroids: np.ndarray  # (n_genres, d)
    item_taste: np.ndarray  # (n_items, d)
    item_pop: np.ndarray  # (n_items,) log-popularity bias
    item_genre: np.ndarray  # (n_items,) genre index
    user_activity: np.ndarray  # (n_users,) how much each user watches and clicks
    mood: np.ndarray  # (n_users,) the genre each user is into right now (set by the history)
    seed: int

    @property
    def n_users(self) -> int:
        return len(self.user_taste)

    @property
    def n_items(self) -> int:
        return len(self.item_taste)

    def taste_now(self, users: np.ndarray) -> np.ndarray:
        return self.user_taste[users] + MOOD_WEIGHT * self.centroids[self.mood[users]]

    def utility(self, users: np.ndarray, items: np.ndarray | None = None) -> np.ndarray:
        """True (hidden) utility of items for users today."""
        it = self.item_taste if items is None else self.item_taste[items]
        pop = self.item_pop if items is None else self.item_pop[items]
        return self.taste_now(users) @ it.T + POP_WEIGHT * pop

    def click_probs(self, users: np.ndarray, slates: np.ndarray) -> np.ndarray:
        """P(click) for each position of each slate: examination (position bias) x attraction."""
        u = self.taste_now(users)[:, None, :]
        it = self.item_taste[slates]
        util = (u * it).sum(-1) + POP_WEIGHT * self.item_pop[slates] + 0.5 * self.user_activity[users][:, None]
        attract = 1 / (1 + np.exp(-(1.2 * util - 4.5)))
        examine = 1 / np.log2(np.arange(slates.shape[1]) + 2)
        return attract * examine[None, :]


MOOD_WEIGHT = 1.3  # how much the genre a user is into right now outweighs their long-run taste
MOOD_STICKINESS = 0.9  # chance of staying in the same genre for the next watch
POP_WEIGHT = 0.6


def make_world(n_users: int = 6000, n_items: int = 2000, dim: int = 16, seed: int = 7) -> World:
    rng = np.random.default_rng(seed)
    centroids = rng.normal(0, 1, (len(GENRES), dim))
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    genre = rng.integers(0, len(GENRES), n_items)
    items = 1.3 * centroids[genre] + rng.normal(0, 0.45, (n_items, dim))
    pop = rng.normal(0, 1, n_items)
    pop = pop - pop.max()  # a long tail: a few hits, most titles rarely watched
    users = np.zeros((n_users, dim))
    liked = []
    for u in range(n_users):
        k = rng.integers(1, 4)  # each user likes one to three genres
        g = rng.choice(len(GENRES), k, replace=False)
        users[u] = rng.dirichlet(np.ones(k)) @ centroids[g]
        liked.append(g)
    users = 1.0 * users + rng.normal(0, 0.3, (n_users, dim))
    activity = rng.normal(0, 1, n_users)
    mood = np.array([g[0] for g in liked])
    return World(users, liked, centroids, items, pop, genre, activity, mood, seed)


@dataclass
class Log:
    """Watch history: one row per (user, item), in time order per user."""

    users: np.ndarray
    items: np.ndarray
    times: np.ndarray


def simulate_history(world: World, mean_events: float = 40, seed: int = 1) -> Log:
    """Each user watches in runs: a few titles of the genre they're into, then their mood moves on.

    Leaves ``world.mood`` at each user's current genre, which is what the online test sees.
    """
    rng = np.random.default_rng(seed)
    u_out, i_out, t_out = [], [], []
    base = world.user_taste @ world.item_taste.T + POP_WEIGHT * world.item_pop
    mood_util = world.centroids @ world.item_taste.T  # (n_genres, n_items)
    for u in range(world.n_users):
        n = int(np.clip(rng.lognormal(np.log(mean_events) + 0.5 * world.user_activity[u] - 0.3, 0.6), 5, 400))
        n = min(n, world.n_items // 2)
        seen = np.zeros(world.n_items, dtype=bool)
        mood = rng.choice(world.user_genres[u])
        items: list[int] = []
        while len(items) < n:
            run = min(n - len(items), int(rng.geometric(1 - MOOD_STICKINESS)))
            score = 1.8 * (base[u] + MOOD_WEIGHT * mood_util[mood])
            p = np.exp(score - score.max())
            p[seen] = 0
            p /= p.sum()
            run = min(run, int((p > 0).sum()))  # tiny catalogues: don't ask for more titles than can be drawn
            picks = rng.choice(world.n_items, run, replace=False, p=p)
            seen[picks] = True
            items.extend(int(i) for i in picks)
            if len(items) < n:
                mood = rng.choice(world.user_genres[u]) if rng.random() < 0.7 else rng.integers(len(GENRES))
        world.mood[u] = mood
        u_out.append(np.full(n, u))
        i_out.append(np.array(items))
        t_out.append(np.sort(rng.uniform(0, 1, n)))
    return Log(np.concatenate(u_out), np.concatenate(i_out), np.concatenate(t_out))


@dataclass
class Split:
    train: Log
    val: Log  # each user's second-to-last watches: labels for the ranker
    test: Log  # each user's last watches: evaluation only


def split_by_time(log: Log, n_val: int = 2, n_test: int = 2) -> Split:
    """Leave the most recent watches of every user out: never train on the future."""
    order = np.lexsort((log.times, log.users))
    u, i, t = log.users[order], log.items[order], log.times[order]
    ends = np.r_[np.flatnonzero(np.diff(u)) + 1, len(u)]
    part = np.zeros(len(u), dtype=np.int8)  # 0 train, 1 val, 2 test
    for e in ends:
        part[e - n_test : e] = 2
        part[e - n_test - n_val : e - n_test] = 1

    def pick(k: int) -> Log:
        m = part == k
        return Log(u[m], i[m], t[m])

    return Split(pick(0), pick(1), pick(2))
