import argparse
import hashlib
import html
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

import jieba
import matplotlib
import pandas as pd
import requests

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from wordcloud import WordCloud

import storage
from llm_analysis import load_llm_config, load_topics, run_llm_labels
from report import generate_labeled_reports

BASE_DIR = Path(__file__).resolve().parent
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.bilibili.com/",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9",
}
MIXIN_TABLE = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
]
REQUEST_DELAY = (0.4, 0.7)
VIDEO_COLUMNS = {
    "aid": "视频AVID",
    "bvid": "BV号",
    "title": "视频标题",
    "owner": "UP主",
    "reply_count": "接口评论数",
    "video_date": "视频发布日期",
}
COMMENT_COLUMNS = {
    "rpid": "评论ID",
    "aid": "视频AVID",
    "bvid": "BV号",
    "video_title": "视频标题",
    "video_date": "视频发布日期",
    "sort_mode": "排序方式",
    "root_rpid": "根评论ID",
    "parent_rpid": "父评论ID",
    "user": "用户名",
    "mid": "用户ID",
    "content": "评论内容",
    "like": "点赞量",
    "reply_count": "回复数",
    "comment_time": "评论时间",
    "ip_location": "IP属地",
    "is_reply": "是否楼中楼",
    "root_rank": "一级评论序号",
    "sentiment_label": "情感类别",
    "sentiment_score": "情感得分",
    "topic_label": "主题类别",
    "confidence": "置信度",
}
WORD_COLUMNS = {
    "word": "词语",
    "count": "出现次数",
    "comments": "提及评论数",
    "rate": "评论提及率",
}


def load_cookie():
    cookie = os.environ.get("BILI_COOKIE", "").strip()
    if cookie:
        return cookie
    cookie_file = BASE_DIR / "cookie.txt"
    if cookie_file.exists():
        return cookie_file.read_text(encoding="utf-8").strip()
    return ""


def make_session(cookie):
    session = requests.Session()
    session.headers.update(HEADERS)
    if cookie:
        session.headers["Cookie"] = cookie
    return session


def pause():
    time.sleep(random.uniform(*REQUEST_DELAY))


def clean_name(value):
    value = re.sub(r'[<>:"/\\|?*]', "_", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value[:80] or "video"


def request_json(session, url, params=None, keys=None, retries=3, allow_codes=()):
    last_error = None
    for attempt in range(retries):
        pause()
        current = dict(params or {})
        if keys:
            current = sign_params(current, keys)
        try:
            response = session.get(url, params=current, timeout=25)
            if response.status_code in (412, 429):
                raise RuntimeError(f"请求被限制，HTTP {response.status_code}")
            response.raise_for_status()
            data = response.json()
            code = data.get("code", 0)
            if code in (-352, -412, -509):
                raise RuntimeError(f"B站风控返回 {code}: {data.get('message', '')}")
            if code != 0 and code not in allow_codes:
                raise RuntimeError(f"接口返回 {code}: {data.get('message', '')}")
            return data
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                wait = 2 + attempt * 3
                print(f"请求失败，{wait} 秒后重试：{exc}")
                time.sleep(wait)
    raise RuntimeError(f"请求失败：{last_error}")


def resolve_target(session, raw):
    target = raw.strip()
    if "b23.tv/" in target:
        response = session.get(target, allow_redirects=True, timeout=20)
        response.raise_for_status()
        target = response.url
    bv_match = re.search(r"(BV[0-9A-Za-z]{10})", target)
    if bv_match:
        params = {"bvid": bv_match.group(1)}
    else:
        av_match = re.search(r"(?:av|aid=)(\d+)", target, re.IGNORECASE)
        if not av_match and target.isdigit():
            av_match = re.match(r"(\d+)", target)
        if not av_match:
            raise ValueError("没有识别到 BV 号、AV 号或有效的视频链接")
        params = {"aid": av_match.group(1)}
    data = request_json(
        session,
        "https://api.bilibili.com/x/web-interface/view",
        params,
    )
    video = data["data"]
    pubdate = video.get("pubdate", 0)
    video_date = ""
    if pubdate:
        video_date = datetime.fromtimestamp(pubdate).strftime("%Y-%m-%d %H:%M:%S")
    return {
        "aid": video["aid"],
        "bvid": video.get("bvid", ""),
        "title": video.get("title", ""),
        "owner": (video.get("owner") or {}).get("name", ""),
        "reply_count": (video.get("stat") or {}).get("reply", 0),
        "video_date": video_date,
    }


def get_wbi_keys(session):
    data = request_json(
        session,
        "https://api.bilibili.com/x/web-interface/nav",
        allow_codes=(-101,),
    )
    wbi = (data.get("data") or {}).get("wbi_img") or {}
    img_url = wbi.get("img_url", "")
    sub_url = wbi.get("sub_url", "")
    if not img_url or not sub_url:
        raise RuntimeError("没有获取到 WBI 签名密钥")
    img_key = img_url.rsplit("/", 1)[-1].split(".", 1)[0]
    sub_key = sub_url.rsplit("/", 1)[-1].split(".", 1)[0]
    return img_key, sub_key


def sign_params(params, keys):
    img_key, sub_key = keys
    source = img_key + sub_key
    mixin = "".join(source[index] for index in MIXIN_TABLE)[:32]
    signed = {
        key: str(value).translate(str.maketrans("", "", "!'()*"))
        for key, value in params.items()
    }
    signed["wts"] = str(int(time.time()))
    query = urlencode(sorted(signed.items()))
    signed["w_rid"] = hashlib.md5((query + mixin).encode()).hexdigest()
    return signed


def comment_record(reply, is_reply, sort_mode, root_rpid=0, root_rank=0):
    member = reply.get("member") or {}
    content = reply.get("content") or {}
    control = reply.get("reply_control") or {}
    ctime = reply.get("ctime", 0)
    created = ""
    if ctime:
        created = datetime.fromtimestamp(ctime).strftime("%Y-%m-%d %H:%M:%S")
    location = str(control.get("location", "") or "").replace("IP属地：", "").replace("IP属地:", "").strip()
    return {
        "rpid": reply.get("rpid", 0),
        "root_rpid": root_rpid or reply.get("rpid", 0),
        "parent_rpid": reply.get("parent", 0),
        "user": member.get("uname", ""),
        "mid": member.get("mid", 0),
        "content": content.get("message", ""),
        "like": reply.get("like", 0),
        "reply_count": reply.get("rcount", 0),
        "time": created,
        "ip_location": location,
        "is_reply": is_reply,
        "sort_mode": sort_mode,
        "root_rank": root_rank,
    }


def fetch_children(session, oid, root, count, keys, sort_mode, root_rank):
    records = []
    page = 1
    while page <= max(1, math.ceil(count / 20)):
        params = {
            "oid": oid,
            "type": 1,
            "root": root,
            "ps": 20,
            "pn": page,
        }
        data = request_json(
            session,
            "https://api.bilibili.com/x/v2/reply/reply",
            params,
            keys,
        )
        replies = data.get("data", {}).get("replies") or []
        for reply in replies:
            records.append(comment_record(reply, True, sort_mode, root, root_rank))
        if len(replies) < 20:
            break
        page += 1
    return records


def fetch_children_task(cookie, oid, root, count, keys, sort_mode, root_rank):
    session = make_session(cookie)
    return fetch_children(
        session,
        oid,
        root,
        count,
        keys,
        sort_mode,
        root_rank,
    )


def fetch_comments(
    conn,
    session,
    cookie,
    video,
    keys,
    limit,
    sort_mode,
    with_replies,
    reply_workers,
):
    existing = storage.existing_root_ids(conn, video["aid"], sort_mode)
    current_count = len(existing)
    offset, complete = storage.get_crawl_state(conn, video["aid"], sort_mode)
    if complete:
        offset = ""
    while not complete and (limit <= 0 or current_count < limit):
        params = {
            "oid": video["aid"],
            "type": 1,
            "mode": 3 if sort_mode == "hot" else 2,
            "plat": 1,
            "ps": 30,
            "web_location": 1315875,
            "pagination_str": json.dumps(
                {"offset": offset},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        }
        data = request_json(
            session,
            "https://api.bilibili.com/x/v2/reply/wbi/main",
            params,
            keys,
        )
        result = data.get("data") or {}
        batch = list(result.get("replies") or [])
        batch.extend(result.get("top_replies") or [])
        records = []
        for reply in batch:
            rpid = reply.get("rpid")
            if not rpid or rpid in existing:
                continue
            root_rank = current_count + len(records) + 1
            records.append(comment_record(reply, False, sort_mode, root_rank=root_rank))
            existing.add(rpid)
            if limit and current_count + len(records) >= limit:
                break
        if records:
            storage.save_comments(conn, video, sort_mode, records)
        current_count = storage.root_count(conn, video["aid"], sort_mode)
        cursor = result.get("cursor") or {}
        next_offset = (cursor.get("pagination_reply") or {}).get("next_offset", "")
        complete = int(bool(cursor.get("is_end") or not next_offset))
        storage.save_crawl_state(
            conn,
            video["aid"],
            sort_mode,
            next_offset,
            complete,
        )
        print(f"{video['bvid']} 一级评论进度 {current_count}")
        if complete or not records or (limit and current_count >= limit):
            break
        offset = next_offset
    roots = storage.get_roots(conn, video["aid"], sort_mode)
    if limit > 0:
        roots = roots.head(limit)
    if with_replies and not roots.empty:
        pending = [
            row
            for row in roots.itertuples()
            if int(row.reply_count or 0) > 0 and not storage.reply_done(conn, int(row.rpid))
        ]
        if pending:
            print(f"{video['bvid']} 待抓楼中楼 {len(pending)} 组")
            with ThreadPoolExecutor(max_workers=max(1, reply_workers)) as pool:
                futures = {
                    pool.submit(
                        fetch_children_task,
                        cookie,
                        video["aid"],
                        int(row.rpid),
                        int(row.reply_count),
                        keys,
                        sort_mode,
                        int(row.root_rank),
                    ): int(row.rpid)
                    for row in pending
                }
                done = 0
                for future in as_completed(futures):
                    rpid = futures[future]
                    try:
                        children = future.result()
                        if children:
                            storage.save_comments(conn, video, sort_mode, children)
                        storage.save_reply_done(conn, rpid)
                    except Exception as exc:
                        print(f"楼中楼 {rpid} 抓取失败：{exc}")
                    done += 1
                    if done == 1 or done % 10 == 0 or done == len(pending):
                        print(f"{video['bvid']} 楼中楼进度 {done}/{len(pending)}")
    return storage.load_comments(conn, [video["aid"]], sort_mode, limit)


def load_words(path):
    if not path.exists():
        return set()
    return {
        line.strip().lower()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def clean_text(text):
    text = html.unescape(str(text or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@[0-9A-Za-z_\-\u4e00-\u9fff]+", " ", text)
    text = re.sub(r"\[[^\]]{1,20}\]", " ", text)
    text = re.sub(r"#[^#]{1,30}#", " ", text)
    text = re.sub(
        r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f\u200d]",
        " ",
        text,
    )
    text = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9+#._-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_frequency(comments, stopwords):
    userdict = BASE_DIR / "userdict.txt"
    if userdict.exists():
        for word in userdict.read_text(encoding="utf-8").splitlines():
            if word.strip():
                jieba.add_word(word.strip())
    term_counter = Counter()
    comment_counter = Counter()
    valid_comments = 0
    for content in comments["content"].fillna("").astype(str):
        text = clean_text(content)
        if not text:
            continue
        tokens = []
        for raw_token in jieba.lcut(text, cut_all=False):
            token = raw_token.strip().lower()
            if not token or token in stopwords or len(token) < 2:
                continue
            if re.fullmatch(r"[0-9._-]+", token):
                continue
            if not re.fullmatch(r"[\u4e00-\u9fff]+|[a-z0-9][a-z0-9+#._-]*", token):
                continue
            tokens.append(token)
        if not tokens:
            continue
        valid_comments += 1
        term_counter.update(tokens)
        comment_counter.update(set(tokens))
    if not term_counter:
        return pd.DataFrame(columns=["word", "count", "comments", "rate"])
    rows = [
        {
            "word": word,
            "count": count,
            "comments": comment_counter[word],
            "rate": round(comment_counter[word] / valid_comments, 4),
        }
        for word, count in term_counter.items()
    ]
    return pd.DataFrame(rows).sort_values(
        ["count", "comments", "word"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def find_font():
    candidates = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\Deng.ttf"),
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise RuntimeError("没有找到可用的中文字体")


def draw_bar(frequency, path, title, top_n):
    data = frequency.head(top_n).iloc[::-1]
    font = FontProperties(fname=str(find_font()))
    fig, ax = plt.subplots(figsize=(12, max(6, len(data) * 0.34)))
    ax.barh(data["word"], data["count"], color="#2f80ed")
    ax.set_title(f"{title} - 词频 Top {len(data)}", fontproperties=font, fontsize=17)
    ax.set_xlabel("出现次数", fontproperties=font, fontsize=12)
    for label in ax.get_yticklabels():
        label.set_fontproperties(font)
        label.set_fontsize(11)
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def draw_cloud(frequency, path):
    weighted = {
        row.word: int(row.count)
        for row in frequency.head(300).itertuples()
    }
    cloud = WordCloud(
        font_path=str(find_font()),
        width=1600,
        height=1000,
        background_color="white",
        max_words=200,
        prefer_horizontal=0.9,
        collocations=False,
        margin=4,
    )
    cloud.generate_from_frequencies(weighted)
    cloud.to_file(path)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("targets", nargs="*", help="BV号、AV号或视频网址，可输入多个")
    parser.add_argument("--targets-file")
    parser.add_argument("--max-comments", type=int, default=1000)
    parser.add_argument("--sort", choices=["hot", "time"], default="hot")
    parser.add_argument("--replies", action="store_true")
    parser.add_argument("--reply-workers", type=int, default=3)
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--output", default="output")
    parser.add_argument("--batch-name")
    parser.add_argument("--period", choices=["month", "quarter", "year"], default="quarter")
    parser.add_argument("--no-wordcloud", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--cache-db", default=str(BASE_DIR / "cache" / "comments.db"))
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--llm-config", default=str(BASE_DIR / "llm_config.json"))
    parser.add_argument("--llm-batch-size", type=int)
    parser.add_argument("--llm-workers", type=int)
    parser.add_argument("--topics-file", default=str(BASE_DIR / "topics.txt"))
    return parser.parse_args()


def collect_targets(args):
    targets = list(args.targets)
    if args.targets_file:
        path = Path(args.targets_file)
        if not path.exists():
            raise RuntimeError(f"找不到目标文件：{path}")
        targets.extend(
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        )
    if not targets:
        entered = input("请输入视频号或网址：").strip()
        if entered:
            targets.append(entered)
    result = []
    seen = set()
    for target in targets:
        if target not in seen:
            seen.add(target)
            result.append(target)
    return result


def main():
    global REQUEST_DELAY
    args = parse_args()
    if args.llm and args.no_llm:
        raise RuntimeError("--llm 和 --no-llm 不能同时使用")
    if args.fast:
        REQUEST_DELAY = (0.2, 0.35)
    targets = collect_targets(args)
    if not targets:
        raise SystemExit("没有输入视频号或网址")
    llm_config = load_llm_config(args.llm_config)
    if args.llm_batch_size is not None:
        llm_config["batch_size"] = args.llm_batch_size
    if args.llm_workers is not None:
        llm_config["workers"] = args.llm_workers
    if args.llm and not llm_config.get("api_key"):
        raise RuntimeError("启用了 LLM，但没有配置 LLM_API_KEY")
    cookie = load_cookie()
    session = make_session(cookie)
    conn = storage.open_db(args.cache_db)
    print("正在获取 WBI 密钥")
    keys = get_wbi_keys(session)
    print(f"排序：{'热门' if args.sort == 'hot' else '时间'}")
    videos = []
    frames = []
    for target in targets:
        try:
            print(f"正在解析视频：{target}")
            video = resolve_target(session, target)
            if any(existing["aid"] == video["aid"] for existing in videos):
                print(f"视频已在本批次中，跳过：{video['bvid']}")
                continue
            storage.save_video(conn, video)
            videos.append(video)
            print(f"视频：{video['title']}")
            print(f"UP主：{video['owner']}")
            print(f"接口评论数：{video['reply_count']}")
            frame = fetch_comments(
                conn,
                session,
                cookie,
                video,
                keys,
                max(0, args.max_comments),
                args.sort,
                args.replies,
                max(1, args.reply_workers),
            )
            if not frame.empty:
                frames.append(frame)
        except Exception as exc:
            print(f"视频处理失败：{target}，{exc}")
    if not frames:
        raise SystemExit("没有获取到评论")
    comments = pd.concat(frames, ignore_index=True).drop_duplicates("rpid")
    comments = comments.sort_values(
        ["video_date", "comment_time", "is_reply", "like"],
        ascending=[True, True, True, False],
    ).reset_index(drop=True)
    if comments["ip_location"].fillna("").astype(str).str.strip().eq("").all():
        print("提示：本次没有获取到 IP 属地，请配置有效的 B 站 Cookie 后重试")
    stopwords = load_words(BASE_DIR / "stopwords.txt")
    print("正在分词并统计词频")
    frequency = build_frequency(comments, stopwords)
    if frequency.empty:
        raise SystemExit("清洗后没有可用于统计的词语")
    output_dir = Path(args.output).expanduser().resolve()
    if args.batch_name:
        folder_name = args.batch_name
    elif len(videos) == 1:
        folder_name = f"{videos[0]['bvid']}_{videos[0]['title']}"
    else:
        folder_name = f"{len(videos)}个视频_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    folder = output_dir / clean_name(folder_name)
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(videos).rename(columns=VIDEO_COLUMNS).to_csv(
        folder / "videos.csv",
        index=False,
        encoding="utf-8-sig",
    )
    comments.rename(columns=COMMENT_COLUMNS).to_csv(
        folder / "comments.csv",
        index=False,
        encoding="utf-8-sig",
    )
    frequency.rename(columns=WORD_COLUMNS).to_csv(
        folder / "word_freq.csv",
        index=False,
        encoding="utf-8-sig",
    )
    chart_title = videos[0]["title"] if len(videos) == 1 else "廉洁文化视频评论"
    draw_bar(frequency, folder / "top30.png", chart_title, args.top)
    if not args.no_wordcloud:
        print("正在生成词云")
        draw_cloud(frequency, folder / "wordcloud.png")
    should_run_llm = args.llm or (not args.no_llm and bool(llm_config.get("api_key")))
    labels = pd.DataFrame()
    if should_run_llm:
        if not llm_config.get("api_key"):
            raise RuntimeError("启用了 LLM，但没有配置 LLM_API_KEY")
        topics = load_topics(args.topics_file)
        print("正在调用 LLM 标注情感和主题")
        try:
            labels = run_llm_labels(
                conn,
                comments,
                llm_config,
                topics,
                int(llm_config["batch_size"]),
                int(llm_config["workers"]),
            )
        except Exception as exc:
            print(f"LLM 标注失败，继续生成普通统计：{exc}")
    elif args.no_llm:
        print("已跳过 LLM 标注")
    else:
        print("没有配置 LLM_API_KEY，已跳过情感和主题标注")
    if not labels.empty:
        labels = labels[
            [
                "rpid",
                "sentiment_label",
                "sentiment_score",
                "topic_label",
                "confidence",
            ]
        ]
        comments = comments.merge(labels, on="rpid", how="left")
        comments.rename(columns=COMMENT_COLUMNS).to_csv(
            folder / "comments.csv",
            index=False,
            encoding="utf-8-sig",
        )
        generate_labeled_reports(comments, folder, args.period)
    print(f"完成，共统计 {len(comments)} 条评论、{len(frequency)} 个词")
    print(f"输出目录：{folder}")
    print(frequency.head(20).to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已停止")
        sys.exit(1)
    except Exception as exc:
        print(f"运行失败：{exc}")
        sys.exit(1)
