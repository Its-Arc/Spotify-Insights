"""
Spotify Listening History Dataset Generator
Generates 4000 rows of realistic listening data.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import hashlib

np.random.seed(42)
random.seed(42)

# ── Catalogue ──────────────────────────────────────────────────────────────────

GENRES = {
    "Pop":        ["Synth-Pop", "Indie Pop", "Electropop", "Dream Pop"],
    "Hip-Hop":    ["Trap", "Conscious Rap", "Boom Bap", "Lo-fi Hip-Hop"],
    "Rock":       ["Alternative Rock", "Indie Rock", "Classic Rock", "Post-Rock"],
    "EDM":        ["House", "Techno", "Drum & Bass", "Future Bass"],
    "R&B":        ["Neo-Soul", "Contemporary R&B", "Soul", "Funk"],
    "Classical":  ["Baroque", "Romantic", "Contemporary Classical", "Chamber"],
    "Jazz":       ["Smooth Jazz", "Bebop", "Fusion", "Swing"],
    "Latin":      ["Reggaeton", "Salsa", "Latin Pop", "Bachata"],
}

GENRE_WEIGHTS = [0.28, 0.22, 0.15, 0.12, 0.10, 0.05, 0.04, 0.04]

ARTISTS = {
    "Pop":       ["Taylor Swift", "Dua Lipa", "Harry Styles", "Olivia Rodrigo", "The Weeknd",
                  "Billie Eilish", "Ed Sheeran", "Ariana Grande"],
    "Hip-Hop":   ["Drake", "Kendrick Lamar", "Travis Scott", "J. Cole", "Post Malone",
                  "21 Savage", "Lil Baby", "Future"],
    "Rock":      ["Arctic Monkeys", "Radiohead", "Tame Impala", "The Strokes", "Coldplay",
                  "Foo Fighters", "Imagine Dragons", "Linkin Park"],
    "EDM":       ["Calvin Harris", "Martin Garrix", "Marshmello", "Deadmau5", "Skrillex",
                  "Flume", "ODESZA", "Disclosure"],
    "R&B":       ["Frank Ocean", "SZA", "H.E.R.", "Daniel Caesar", "Jhené Aiko",
                  "Brent Faiyaz", "Summer Walker", "The Internet"],
    "Classical": ["Beethoven", "Mozart", "Bach", "Chopin", "Debussy",
                  "Tchaikovsky", "Brahms", "Vivaldi"],
    "Jazz":      ["Miles Davis", "John Coltrane", "Bill Evans", "Charles Mingus",
                  "Thelonious Monk", "Herbie Hancock", "Pat Metheny", "Norah Jones"],
    "Latin":     ["Bad Bunny", "J Balvin", "Ozuna", "Maluma", "Rosalía",
                  "Shakira", "Daddy Yankee", "Anuel AA"],
}

TRACKS = {
    "Pop": [
        ("Anti-Hero", "Midnights"),("Levitating", "Future Nostalgia"),("As It Was", "Harry's House"),
        ("good 4 u", "SOUR"),("Blinding Lights", "After Hours"),("Happier Than Ever", "Happier Than Ever"),
        ("Shape of You", "÷"),("7 Rings", "Thank U, Next"),("Watermelon Sugar","Fine Line"),
        ("drivers license","SOUR"),("Stay","Stay"),("Bad Guy","When We All Fall Asleep"),
    ],
    "Hip-Hop": [
        ("God's Plan","Scorpion"),("HUMBLE.","DAMN."),("SICKO MODE","Astroworld"),
        ("No Role Modelz","2014 Forest Hills Drive"),("Rockstar","beerbongs & bentleys"),
        ("Savage","Savage Mode II"),("The Box","Please Excuse Me for Being Antisocial"),
        ("Life Is Good","Life Is Good"),("Way 2 Sexy","Certified Lover Boy"),("Rich Flex","Her Loss"),
    ],
    "Rock": [
        ("Do I Wanna Know?","AM"),("Creep","Pablo Honey"),("The Less I Know the Better","Currents"),
        ("Last Nite","Is This It"),("The Scientist","A Rush of Blood to the Head"),
        ("Best of You","In Your Honor"),("Radioactive","Night Visions"),
        ("In the End","Hybrid Theory"),("505","AM"),("R U Mine?","AM"),
    ],
    "EDM": [
        ("Summer","Motion"),("Animals","Tremors"),("Alone","Alone"),
        ("Strobe","For Lack of a Better Name"),("Scary Monsters","Scary Monsters"),
        ("Never Be Alone","Skin"),("A Moment Apart","A Moment Apart"),
        ("You & Me","Settle"),("Lean On","Peace Is the Mission"),("Titanium","Nothing but the Beat"),
    ],
    "R&B": [
        ("Nights","Blonde"),("Kill Bill","SOS"),("Best Part","Case Study 01"),
        ("Get You","Case Study 01"),("The Worst","Souled Out"),
        ("Gravity","Sonder Son"),("Whats the Use?","Blank Face LP"),
        ("Come Thru","Freudian"),("In My Room","DAMN."),("Prom","Channel ORANGE"),
    ],
    "Classical": [
        ("Für Elise","Für Elise"),("Moonlight Sonata","Piano Sonata No. 14"),
        ("Symphony No. 5","Symphony No. 5"),("Canon in D","Canon in D"),
        ("Clair de lune","Suite bergamasque"),("The Four Seasons","The Four Seasons"),
        ("Requiem","Requiem"),("Gymnopédie No.1","Gymnopédies"),
    ],
    "Jazz": [
        ("So What","Kind of Blue"),("A Love Supreme","A Love Supreme"),
        ("My Funny Valentine","Cookin'"),("Autumn Leaves","Portrait in Jazz"),
        ("Take Five","Time Out"),("All Blues","Kind of Blue"),
        ("Mercy Mercy Mercy","Mercy Mercy Mercy!"),("Maiden Voyage","Maiden Voyage"),
    ],
    "Latin": [
        ("Tití Me Preguntó","Un Verano Sin Ti"),("Con Calma","Con Calma"),
        ("Dakiti","El Último Tour Del Mundo"),("Mi Gente","Vibras"),
        ("Te Boté","Te Boté"),("MAMIII","Las Letras Ya No Salen"),
        ("Gasolina","Barrio Fino"),("La Bicicleta","Carlos & Claudia"),
    ],
}

DEVICE_TYPES = ["mobile", "desktop", "tablet"]
DEVICE_WEIGHTS = [0.55, 0.35, 0.10]

# ── Helpers ────────────────────────────────────────────────────────────────────

def session_id_for(ts: datetime) -> str:
    key = f"{ts.year}-{ts.month}-{ts.day}-{ts.hour // 2}"
    return "sess_" + hashlib.md5(key.encode()).hexdigest()[:8]


def weighted_hour() -> int:
    """Night-heavy hour distribution."""
    hours = list(range(24))
    # base weight 1, peaks in evening
    base = [1]*24
    for h in [20, 21, 22, 23, 0, 1]:
        base[h] = 4
    for h in [17, 18, 19]:
        base[h] = 2.5
    for h in [7, 8, 9]:
        base[h] = 1.5
    total = sum(base)
    probs = [w / total for w in base]
    return np.random.choice(hours, p=probs)


def weighted_weekday() -> int:
    """Weekend-heavy day distribution (0=Mon, 6=Sun)."""
    weights = [1.0, 1.0, 1.1, 1.1, 1.5, 2.5, 2.3]
    total = sum(weights)
    return np.random.choice(7, p=[w / total for w in weights])


# ── Generator ─────────────────────────────────────────────────────────────────

def generate_dataset(n: int = 4000) -> pd.DataFrame:
    records = []

    # Build a pool of "favourite" tracks that get repeated
    genre_list = list(GENRES.keys())
    fav_genres = np.random.choice(genre_list, size=3, replace=False,
                                  p=GENRE_WEIGHTS).tolist()

    start_date = datetime(2024, 1, 1)
    end_date   = datetime(2025, 4, 1)
    total_secs = int((end_date - start_date).total_seconds())

    # Pre-pick favourite tracks for repeat behaviour
    fav_tracks = []
    for g in fav_genres:
        for _ in range(3):
            track, album = random.choice(TRACKS[g])
            artist = random.choice(ARTISTS[g])
            fav_tracks.append((g, track, artist, album))

    for _ in range(n):
        # decide genre – bias toward favourite genres
        if random.random() < 0.65 and fav_genres:
            genre = random.choice(fav_genres)
        else:
            genre = np.random.choice(genre_list, p=GENRE_WEIGHTS)

        sub_genre = random.choice(GENRES[genre])

        # decide track – repeat bias
        if random.random() < 0.30 and fav_tracks:
            fav = random.choice([f for f in fav_tracks if f[0] == genre] or fav_tracks)
            genre, track_name, artist_name, album_name = fav
        else:
            track_name, album_name = random.choice(TRACKS[genre])
            artist_name = random.choice(ARTISTS[genre])

        # timestamp: weekend + night biased
        day_offset = int(weighted_weekday()) + (np.random.randint(0, (end_date - start_date).days // 7)) * 7
        day_offset = min(day_offset, (end_date - start_date).days - 1)
        ts = start_date + timedelta(days=int(day_offset),
                                    hours=int(weighted_hour()),
                                    minutes=int(random.randint(0, 59)),
                                    seconds=int(random.randint(0, 59)))

        duration_ms = int(np.random.normal(210_000, 50_000))
        duration_ms = max(60_000, min(600_000, duration_ms))

        skipped = random.random() < 0.18
        ms_played = int(duration_ms * random.uniform(0.05, 0.3)) if skipped \
                    else int(duration_ms * random.uniform(0.70, 1.0))

        records.append({
            "user_id":       "usr_01",
            "track_name":    track_name,
            "artist_name":   artist_name,
            "album_name":    album_name,
            "genre":         genre,
            "sub_genre":     sub_genre,
            "release_year":  random.randint(1990, 2024),
            "duration_ms":   duration_ms,
            "popularity":    int(np.clip(np.random.normal(65, 18), 0, 100)),
            "explicit":      random.random() < 0.35,
            "played_at":     ts,
            "ms_played":     ms_played,
            "skipped":       skipped,
            "shuffle":       random.random() < 0.45,
            "device_type":   np.random.choice(DEVICE_TYPES, p=DEVICE_WEIGHTS),
            "session_id":    session_id_for(ts),
        })

    df = pd.DataFrame(records).sort_values("played_at").reset_index(drop=True)
    return df


def load_or_generate(path: str = "spotify_data.parquet") -> pd.DataFrame:
    import os
    if os.path.exists(path):
        return pd.read_parquet(path)
    df = generate_dataset(4000)
    df.to_parquet(path, index=False)
    return df


if __name__ == "__main__":
    df = generate_dataset(4000)
    df.to_parquet("spotify_data.parquet", index=False)
    print(f"Generated {len(df)} rows → spotify_data.parquet")
    print(df.dtypes)
    print(df.head(3))
