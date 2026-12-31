"""Weekly playlists of never- and rarely-played songs that sound alike."""

import argparse
import collections
import datetime as dt
import hashlib
import json
import os
import pathlib
import re
import secrets
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

NAME = "Weekly Discovery"
TOP_NAME = "Top Songs This Month"
TOP_DAYS = 30  # by date, the first Monday of a month would have only a few days of plays
TASTE_DAYS = 90  # what counts as "listening to lately"
REST_WEEKS = 8  # a suggested song isn't suggested again for this long
RARE = 10  # fewer plays than this is "rarely played"
PER_ARTIST = 2  # in one playlist
SEEDS_TRIED = 40
SECONDS = (60, 600)  # leaves out interludes and hour-long mixes

# Game soundtracks stay out: any genre with the word "game", and these album artists, whose
# albums are tagged "Soundtrack", "Score" or nothing.
GAME_GENRE = re.compile(r"\bgames?\b", re.IGNORECASE)
GAME_ARTISTS = {
    "arc system works",
    "atlus",
    "celeste strawberry jams",
    "daisuke ishiwatari",
    "falcom sound team jdk",
    "lena raine",
}


def psql(query):
    """AudioMuse-AI's database, through its container."""
    cmd = ["podman", "exec", "audiomuse-postgres", "psql", "-U", "audiomuse"]
    cmd += ["-d", "audiomusedb", "-v", "ON_ERROR_STOP=1", "-AtF", "\t", "-c", query]
    return subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True).stdout


class Navidrome:
    def __init__(self, url, user, password):
        self.url, self.user, self.password = url, user, password

    def call(self, endpoint, **params):
        salt = secrets.token_hex(8)
        token = hashlib.md5((self.password + salt).encode()).hexdigest()
        params |= {"u": self.user, "t": token, "s": salt}
        params |= {"v": "1.16.1", "c": "music-discovery", "f": "json"}
        body = urllib.parse.urlencode(params, doseq=True).encode()
        with urllib.request.urlopen(f"{self.url}/rest/{endpoint}", body, timeout=60) as r:
            reply = json.load(r)["subsonic-response"]
        if reply["status"] != "ok":
            raise RuntimeError(f"Navidrome, {endpoint}: {reply['error']['message']}")
        return reply

    def wait(self):
        """After a power cut the timer catches up while Navidrome is still starting."""
        for _ in range(24):
            try:
                return self.call("ping")
            except urllib.error.URLError:
                time.sleep(5)
        return self.call("ping")

    def songs(self):
        """Every song the user can see, with their own play counts and stars."""
        found, page = [], 500
        while True:
            reply = self.call(
                "search3", query="", artistCount=0, albumCount=0,
                songCount=page, songOffset=len(found),
            )
            batch = reply.get("searchResult3", {}).get("song", [])
            found += batch
            if len(batch) < page:
                return found

    def save(self, name, comment, song_ids):
        """Replace the playlist's songs, keeping its id (so pins and downloads survive)."""
        lists = self.call("getPlaylists").get("playlists", {}).get("playlist", [])
        mine = [p for p in lists if p["name"] == name and p["owner"] == self.user]
        target = {"playlistId": mine[0]["id"]} if mine else {"name": name}
        made = self.call("createPlaylist", songId=song_ids, **target)
        self.call("updatePlaylist", playlistId=made["playlist"]["id"], comment=comment)


def fingerprints(server_id):
    rows = psql(
        "SELECT m.provider_track_id, encode(e.embedding, 'hex')"
        " FROM embedding e JOIN track_server_map m USING (item_id)"
        f" WHERE m.server_id = '{server_id}' AND e.embedding IS NOT NULL"
    )
    pairs = (line.split("\t") for line in rows.splitlines())
    return {k: np.frombuffer(bytes.fromhex(v), dtype=np.float32) for k, v in pairs}


def plays_since(database, user, since):
    """(song id, plays) since then, most played first. The API only has all-time counts."""
    db = sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=30)
    try:
        return db.execute(
            "SELECT s.media_file_id, count(*) FROM scrobbles s JOIN user u ON u.id = s.user_id"
            " WHERE u.user_name = ? AND s.submission_time >= ?"
            " GROUP BY 1 ORDER BY 2 DESC, max(s.submission_time) DESC",
            (user, int(since.timestamp())),
        ).fetchall()
    finally:
        db.close()


def unit(m):
    return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-9)


def same_song(song):
    return song.get("artist", "").casefold(), song["title"].casefold()


def from_a_game(song):
    genres = [song.get("genre", "")] + [g["name"] for g in song.get("genres", [])]
    by = {a["name"].casefold() for a in song.get("albumArtists", [])}
    by.add(song.get("displayAlbumArtist", "").casefold())
    return bool(by & GAME_ARTISTS) or any(GAME_GENRE.search(g) for g in genres)


def grow(seed, vectors, artists, free, size):
    """Add the closest song to seed + playlist so far, until it is full."""
    picked, count = [seed], {artists[seed]: 1}
    free = free.copy()
    free[seed] = False
    while len(picked) < size:
        if count[artists[picked[-1]]] >= PER_ARTIST:
            free &= artists != artists[picked[-1]]
        if not free.any():
            break
        target = vectors[seed] + unit(vectors[picked].mean(axis=0))
        best = int(np.argmax(np.where(free, vectors @ target, -np.inf)))
        picked.append(best)
        free[best] = False
        count[artists[best]] = count.get(artists[best], 0) + 1
    return picked


def in_order(picked, vectors):
    """Each song is followed by the most similar one left."""
    left, order = picked[1:], picked[:1]
    while left:
        order.append(max(left, key=lambda i: float(vectors[i] @ vectors[order[-1]])))
        left.remove(order[-1])
    return order


def make_mixes(vectors, artists, taste, count, size, rng, centres):
    """`count` tight playlists with no song in common, near the taste, unlike `centres` (added to)."""
    if len(taste):
        # closeness to the 5 most similar songs they like, not to an average of everything
        close = vectors @ taste.T
        close[close > 0.9999] = -1  # a liked song is no evidence for itself
        near = np.sort(close, axis=1)[:, -5:].mean(axis=1)
    else:
        near = rng.random(len(vectors))
    free = np.ones(len(vectors), dtype=bool)
    mixes = []
    for _ in range(count):
        pool = np.flatnonzero(free)
        pool = pool[np.argsort(-near[pool])][: max(SEEDS_TRIED, len(pool) // 3)]
        best = None
        for seed in rng.permutation(pool)[:SEEDS_TRIED]:
            picked = grow(int(seed), vectors, artists, free, size)
            if len(picked) < size:
                continue
            centre = unit(vectors[picked].mean(axis=0))
            score = float((vectors[picked] @ centre).mean())
            score -= max((float(centre @ c) for c in centres), default=0) / 2
            if best is None or score > best[0]:
                best = score, picked, centre
        if best is None:
            break
        mixes.append(in_order(best[1], vectors))
        centres.append(best[2])
        free[best[1]] = False
    return mixes


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--url", default="http://127.0.0.1:4533")
    args.add_argument("--database", default="/var/lib/navidrome/navidrome.db")
    args.add_argument("--new", type=int, default=2, help="playlists of never-played songs")
    args.add_argument("--rare", type=int, default=2, help="playlists of rarely-played songs")
    args.add_argument("--songs", type=int, default=25)
    args.add_argument("--dry-run", action="store_true", help="print them, change nothing")
    args = args.parse_args()

    row = psql(
        "SELECT server_id, creds FROM music_servers"
        " WHERE is_default AND server_type = 'navidrome'"
    ).strip()
    if not row:
        sys.exit("AudioMuse-AI has no Navidrome server set as its default")
    server_id, creds = row.split("\t", 1)
    creds = json.loads(creds)
    if not (creds.get("user") and creds.get("password")):
        sys.exit("AudioMuse-AI's Navidrome login has no user or password")
    navidrome = Navidrome(args.url, creds["user"], creds["password"])
    navidrome.wait()

    prints = fingerprints(server_id)
    library = navidrome.songs()
    # out of the taste too, or the playlists would lean towards what sounds like them
    games = {s["id"] for s in library if from_a_game(s)}
    songs = [s for s in library if s["id"] in prints and s["id"] not in games]
    if not songs:
        sys.exit("no song in Navidrome has a fingerprint in AudioMuse-AI")
    raw = np.nan_to_num(np.stack([prints[s["id"]] for s in songs]))
    vectors = unit(raw - raw.mean(axis=0))  # what sets a song apart from the library

    now = dt.datetime.now(dt.timezone.utc)
    since = (now - dt.timedelta(days=TASTE_DAYS)).strftime("%Y-%m-%dT%H:%M:%S")
    liked = [
        s.get("userRating", 0) != 1 and ("starred" in s or s.get("played", "") >= since)
        for s in songs
    ]

    state = pathlib.Path(os.environ.get("STATE_DIRECTORY", "/var/lib/music-discovery"))
    state = state / "suggested.json"
    oldest = (now - dt.timedelta(weeks=REST_WEEKS, days=-1)).isoformat()
    suggested = json.loads(state.read_text()) if state.exists() else {}
    suggested = {k: when for k, when in suggested.items() if when > oldest}

    # the month's top songs; copies count together, and the most played copy is the one used
    recent, copy = collections.Counter(), {}
    known = {s["id"]: s for s in library if s["id"] not in games}
    month_ago = now - dt.timedelta(days=TOP_DAYS)
    for song_id, count in plays_since(args.database, creds["user"], month_ago):
        if song_id in known:
            key = same_song(known[song_id])
            recent[key] += count
            copy.setdefault(key, known[song_id])
    top = recent.most_common(args.songs)

    # plays of every copy (single, album, compilation) count together
    plays = collections.Counter()
    for s in library:
        plays[same_song(s)] += s.get("playCount", 0)
    kinds = [
        ("never played", args.new, range(0, 1)),
        (f"played 1 to {RARE - 1} times", args.rare, range(1, RARE)),
    ]
    print(f"{creds['user']}: {len(library)} songs, {len(games)} from games left out, {len(songs)} others analysed")

    everyone = np.array([s.get("artist", "") for s in songs])
    rng = np.random.default_rng()
    mixes, centres = [], []
    for kind, count, wanted in kinds:
        fits, seen = [], {key for key, _ in top}  # those have their own playlist
        for i, s in enumerate(songs):
            key = same_song(s)
            length_ok = SECONDS[0] <= s.get("duration", 0) <= SECONDS[1]
            if plays[key] not in wanted or key in seen or not length_ok or s.get("userRating", 0) == 1:
                continue
            seen.add(key)
            fits.append(i)
        rested = [i for i in fits if songs[i]["id"] not in suggested]
        # nearly everything suggested already: start over rather than scrape the barrel
        pool = np.array(rested if len(rested) >= 3 * count * args.songs else fits, dtype=int)
        print(f"{kind}: {len(fits)} songs, {len(pool)} to choose from")
        made = make_mixes(
            vectors[pool], everyone[pool], vectors[np.array(liked)], count, args.songs, rng, centres
        )
        if len(made) < count:
            sys.exit(f"not enough songs {kind} to fill the playlists")
        mixes += [(kind, pool[mix]) for mix in made]

    everyday = float((vectors @ unit(vectors.mean(axis=0))).mean())
    for number, (kind, mix) in enumerate(mixes, 1):
        picked = [songs[i] for i in mix]
        v = vectors[mix]
        alike = float((v @ unit(v.mean(axis=0))).mean())
        print(f"\n{NAME} {number}: {kind} (likeness {alike:.2f}, any songs {everyday:.2f})")
        for s in picked:
            print(f"  {s.get('artist', '?')} - {s['title']}")
        if args.dry_run:
            continue
        artists = list(dict.fromkeys(s.get("artist", "?") for s in picked))[:4]
        day = dt.date.today()
        comment = f"{day.day} {day:%b %Y}: {kind}, sound alike. {', '.join(artists)}…"
        navidrome.save(f"{NAME} {number}", comment, [s["id"] for s in picked])
        suggested |= {s["id"]: now.isoformat() for s in picked}
        state.parent.mkdir(parents=True, exist_ok=True)
        temporary = state.with_suffix(".tmp")
        temporary.write_text(json.dumps(suggested))
        temporary.replace(state)

    print(f"\n{TOP_NAME} (last {TOP_DAYS} days)")
    for key, count in top:
        print(f"  {count} x {copy[key].get('artist', '?')} - {copy[key]['title']}")
    if top and not args.dry_run:
        day = dt.date.today()
        comment = f"{day.day} {day:%b %Y}: most played of the last {TOP_DAYS} days, top song first."
        navidrome.save(TOP_NAME, comment, [copy[key]["id"] for key, _ in top])


if __name__ == "__main__":
    main()
