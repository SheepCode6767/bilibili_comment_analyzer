# B站评论与舆情分析工具

输入 BV 号、AV 号或视频链接，抓取评论、IP 属地和点赞量，使用 LLM 标注情感与主题，并生成词频图、议题变化图、情感分布图和地区热力图。

Windows 下可以直接双击 `run.bat`，也可以按下面的方式运行。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py BV1EVC7zzEFw --max-comments 1000
```

直接运行后输入视频地址：

```powershell
python main.py
```

一次分析多个视频：

```powershell
python main.py BV1xxxxxxxxx BV1yyyyyyyyy --max-comments 1000 --batch-name 廉洁文化五年评论
```

也可以把视频号或网址逐行写入 `targets.txt`：

```powershell
python main.py --targets-file targets.txt --max-comments 1000
```

常用参数：

```text
--max-comments 1000   最多抓取一级评论数，0 表示不限制
--replies             额外抓取楼中楼
--reply-workers 3     楼中楼并发数
--sort hot            热门排序，也可使用 time
--top 30              柱状图显示前多少个词
--period quarter      议题趋势时间粒度：month、quarter、year
--no-wordcloud        不生成词云
--output output       输出目录
--batch-name 名称     多个视频的输出目录名称
--fast                进一步缩短请求间隔，速度更快但更容易触发风控
--llm                 启用 LLM 情感和主题标注
--no-llm              跳过 LLM
--llm-batch-size 25   每次请求标注的评论数
--llm-workers 2       LLM 并发请求数
```

抓取结果存入 `cache/comments.db`，评论和楼中楼都会自动去重。中断后重新运行同一视频会从缓存继续，不会重新抓取已经完成的页面。

IP 属地需要有效的 B 站 Cookie。可以在程序目录创建 `cookie.txt`，内容填写浏览器中的 B 站 Cookie，也可以设置环境变量 `BILI_COOKIE`。没有 Cookie 时点赞、评论时间和内容仍可正常获取。

## LLM 配置

复制 `llm_config.json.example` 为 `llm_config.json`，填写 `api_key`、`base_url` 和 `model`。也可以不保存密钥，直接设置环境变量：

```powershell
$env:LLM_API_KEY="你的密钥"
$env:LLM_BASE_URL="https://api.deepseek.com"
$env:LLM_MODEL="deepseek-chat"
python main.py BV1EVC7zzEFw --llm
```

默认支持 OpenAI 兼容的 `/chat/completions` 接口。配置了 `LLM_API_KEY` 后，即使不写 `--llm` 也会自动执行标注；使用 `--no-llm` 可以跳过。

LLM 只分析情感和主题，不分析立场：

```text
sentiment_label   正面、中性、负面
sentiment_score   -1 到 1
topic_label       议题分类
confidence        模型置信度
```

主题类别在 `topics.txt` 中修改。修改主题类别后缓存会自动失效并重新标注。

## 输出文件

```text
videos.csv
comments.csv
word_freq.csv
top30.png
wordcloud.png
topic_trend.png
topic_trend.csv
sentiment_distribution.png
sentiment_distribution.csv
region_heatmap.png
region_sentiment.csv
topic_sentiment_heatmap.png
topic_sentiment.csv
topic_stats.csv
```

情感或主题图表只会在对应标签存在时生成；没有 IP 属地时会跳过地区热力图。
导出的 CSV 表头和表格索引均使用中文。

停用词在 `stopwords.txt`，专有词在 `userdict.txt`，两者都可以直接编辑。
