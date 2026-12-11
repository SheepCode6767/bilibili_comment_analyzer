import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd


def open_db(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS videos (
            aid INTEGER PRIMARY KEY,
            bvid TEXT,
            title TEXT,
            owner TEXT,
            reply_count INTEGER,
            video_date TEXT
        );
        CREATE TABLE IF NOT EXISTS comments (
            rpid INTEGER PRIMARY KEY,
            aid INTEGER,
            bvid TEXT,
            video_title TEXT,
            video_date TEXT,
            sort_mode TEXT,
            root_rpid INTEGER,
            parent_rpid INTEGER,
            user TEXT,
            mid INTEGER,
            content TEXT,
            like INTEGER,
            reply_count INTEGER,
            comment_time TEXT,
            ip_location TEXT,
            is_reply INTEGER,
            root_rank INTEGER
        );
        CREATE TABLE IF NOT EXISTS crawl_state (
            aid INTEGER,
            sort_mode TEXT,
            next_offset TEXT,
            complete INTEGER,
            updated_at TEXT,
            PRIMARY KEY (aid, sort_mode)
        );
        CREATE TABLE IF NOT EXISTS reply_state (
            rpid INTEGER PRIMARY KEY,
            complete INTEGER,
            updated_at TEXT
        );
        CREATE TABLE IF NOT EXISTS llm_labels (
            rpid INTEGER PRIMARY KEY,
            content_hash TEXT,
            prompt_version TEXT,
            model TEXT,
            sentiment_label TEXT,
            sentiment_score REAL,
            topic_label TEXT,
            confidence REAL,
            raw TEXT,
            updated_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_comments_aid_sort
            ON comments(aid, sort_mode, is_reply, root_rank);
        """
    )
    conn.commit()
    return conn


def save_video(conn, video):
    conn.execute(
        """
        INSERT INTO videos(aid, bvid, title, owner, reply_count, video_date)
        VALUES(?, ?, ?, ?, ?, ?)
        ON CONFLICT(aid) DO UPDATE SET
            bvid=excluded.bvid,
            title=excluded.title,
            owner=excluded.owner,
            reply_count=excluded.reply_count,
            video_date=excluded.video_date
        """,
        (
            video["aid"],
            video["bvid"],
            video["title"],
            video["owner"],
            video["reply_count"],
            video["video_date"],
        ),
    )
    conn.commit()


def save_comments(conn, video, sort_mode, records):
    rows = []
    for item in records:
        rows.append(
            (
                item["rpid"],
                video["aid"],
                video["bvid"],
                video["title"],
                video["video_date"],
                sort_mode,
                item["root_rpid"],
                item["parent_rpid"],
                item["user"],
                item["mid"],
                item["content"],
                item["like"],
                item["reply_count"],
                item["time"],
                item["ip_location"],
                int(item["is_reply"]),
                item["root_rank"],
            )
        )
    conn.executemany(
        """
        INSERT INTO comments(
            rpid, aid, bvid, video_title, video_date, sort_mode,
            root_rpid, parent_rpid, user, mid, content, like,
            reply_count, comment_time, ip_location, is_reply, root_rank
        )
        VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(rpid) DO UPDATE SET
            aid=excluded.aid,
            bvid=excluded.bvid,
            video_title=excluded.video_title,
            video_date=excluded.video_date,
            sort_mode=excluded.sort_mode,
            root_rpid=excluded.root_rpid,
            parent_rpid=excluded.parent_rpid,
            user=excluded.user,
            mid=excluded.mid,
            content=excluded.content,
            like=excluded.like,
            reply_count=excluded.reply_count,
            comment_time=excluded.comment_time,
            ip_location=excluded.ip_location,
            is_reply=excluded.is_reply,
            root_rank=excluded.root_rank
        """,
        rows,
    )
    conn.commit()


def existing_root_ids(conn, aid, sort_mode):
    rows = conn.execute(
        """
        SELECT rpid FROM comments
        WHERE aid=? AND sort_mode=? AND is_reply=0
        """,
        (aid, sort_mode),
    ).fetchall()
    return {row[0] for row in rows}


def root_count(conn, aid, sort_mode):
    row = conn.execute(
        """
        SELECT COUNT(*) FROM comments
        WHERE aid=? AND sort_mode=? AND is_reply=0
        """,
        (aid, sort_mode),
    ).fetchone()
    return row[0] if row else 0


def get_crawl_state(conn, aid, sort_mode):
    row = conn.execute(
        """
        SELECT next_offset, complete FROM crawl_state
        WHERE aid=? AND sort_mode=?
        """,
        (aid, sort_mode),
    ).fetchone()
    if not row:
        return "", 0
    return row[0] or "", int(row[1] or 0)


def save_crawl_state(conn, aid, sort_mode, next_offset, complete):
    conn.execute(
        """
        INSERT INTO crawl_state(aid, sort_mode, next_offset, complete, updated_at)
        VALUES(?, ?, ?, ?, ?)
        ON CONFLICT(aid, sort_mode) DO UPDATE SET
            next_offset=excluded.next_offset,
            complete=excluded.complete,
            updated_at=excluded.updated_at
        """,
        (
            aid,
            sort_mode,
            next_offset,
            int(complete),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )
    conn.commit()


def get_roots(conn, aid, sort_mode):
    return pd.read_sql_query(
        """
        SELECT rpid, reply_count, root_rank
        FROM comments
        WHERE aid=? AND sort_mode=? AND is_reply=0
        ORDER BY root_rank, rpid
        """,
        conn,
        params=(aid, sort_mode),
    )


def reply_done(conn, rpid):
    row = conn.execute(
        "SELECT complete FROM reply_state WHERE rpid=?",
        (rpid,),
    ).fetchone()
    return bool(row and row[0])


def save_reply_done(conn, rpid):
    conn.execute(
        """
        INSERT INTO reply_state(rpid, complete, updated_at)
        VALUES(?, 1, ?)
        ON CONFLICT(rpid) DO UPDATE SET
            complete=1,
            updated_at=excluded.updated_at
        """,
        (rpid, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()


def load_comments(conn, aids, sort_mode, max_roots=0):
    if not aids:
        return pd.DataFrame()
    marks = ",".join("?" for _ in aids)
    df = pd.read_sql_query(
        f"""
        SELECT * FROM comments
        WHERE aid IN ({marks}) AND sort_mode=?
        ORDER BY aid, is_reply, root_rank, like DESC
        """,
        conn,
        params=(*aids, sort_mode),
    )
    if df.empty or max_roots <= 0:
        return df
    roots = df[df["is_reply"] == 0].copy()
    roots = roots.sort_values(["aid", "root_rank"]).groupby("aid").head(max_roots)
    allowed = set(roots["rpid"].tolist())
    return df[
        ((df["is_reply"] == 0) & df["rpid"].isin(allowed))
        | ((df["is_reply"] == 1) & df["root_rpid"].isin(allowed))
    ].copy()


def save_llm_label(conn, rpid, content_hash, prompt_version, model, item, raw):
    conn.execute(
        """
        INSERT INTO llm_labels(
            rpid, content_hash, prompt_version, model,
            sentiment_label, sentiment_score, topic_label,
            confidence, raw, updated_at
        )
        VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(rpid) DO UPDATE SET
            content_hash=excluded.content_hash,
            prompt_version=excluded.prompt_version,
            model=excluded.model,
            sentiment_label=excluded.sentiment_label,
            sentiment_score=excluded.sentiment_score,
            topic_label=excluded.topic_label,
            confidence=excluded.confidence,
            raw=excluded.raw,
            updated_at=excluded.updated_at
        """,
        (
            int(rpid),
            content_hash,
            prompt_version,
            model,
            item["sentiment_label"],
            item["sentiment_score"],
            item["topic_label"],
            item["confidence"],
            raw,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )


def commit_labels(conn):
    conn.commit()


def load_labels(conn):
    return pd.read_sql_query(
        """
        SELECT rpid, content_hash, prompt_version, model,
               sentiment_label, sentiment_score, topic_label, confidence
        FROM llm_labels
        """,
        conn,
    )
