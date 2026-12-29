from datetime import timezone, datetime

from . import store
from .config import (Config, load_config, get_daily_webhook_url, get_github_token,
                     get_llm_api_key, get_translate_api_key, get_embedding_api_key)
from .embedder import Embedder, RemoteEmbedder, build_text
from .trending_fetcher import fetch_trending
from .github_enricher import enrich
from .discord_notifier import send
from .translator import llm_translate_batch


def run(config: Config, webhook_url: str | None, github_token, embedder, today=None,
        fetcher=fetch_trending, enricher=enrich, notifier=send,
        translate_batch=None) -> None:
    today = today or datetime.now(timezone.utc).date().isoformat()

    raw = fetcher(since=config.trending_since, language=config.languages[0]
                  if config.languages else None)
    enriched = []
    for item in raw:
        meta = enricher(item["full_name"], token=github_token)
        if meta:
            meta["stars_today"] = item.get("stars_today")   # 今日新增 star(来自 trending 页)
            enriched.append(meta)

    if not enriched:
        print("没有可用项目,跳过本次。")
        return

    # 中文描述:LLM 批量翻译(内部已重试);失败则保留英文原文
    descs = [p.get("description") for p in enriched]
    zh = translate_batch(descs) if translate_batch else None
    if zh is None:
        if translate_batch:
            print("⚠ LLM 翻译失败,描述将保留英文(请检查 TRANSLATE_API_KEY 是否有效)")
        zh = [d or "" for d in descs]
    for p, z in zip(enriched, zh):
        p["description_zh"] = z
    # 译文=原文说明该条没翻成中文,推送会显示英文;必须留痕,避免降级静默持续
    untranslated = sum(1 for p in enriched
                       if p.get("description") and p["description_zh"] == p["description"])
    if untranslated:
        print(f"⚠ {untranslated}/{len(enriched)} 个描述未能翻译成中文(将以英文推送)")

    texts = [build_text(p) for p in enriched]
    vecs = embedder.encode(texts)

    projects, embeddings = store.load(config.data_dir)
    projects, embeddings = store.upsert(projects, embeddings, enriched, vecs, today)
    store.save(config.data_dir, projects, embeddings)
    print(f"已写入 {len(enriched)} 个项目,库总量 {len(projects)}。")

    if notifier is None or not webhook_url:
        return
    # 按「今日新增 star」降序推送(无该数据的回退用总 star)
    top = sorted(enriched, key=lambda p: (p.get("stars_today") or 0, p.get("stars", 0)),
                 reverse=True)[:config.daily_top_n]
    try:
        notifier(webhook_url, top, f"🔥 GitHub Trending {today}")
    except Exception as exc:
        # 日报失败不能阻断 Actions 提交数据,异常原文可能包含 Webhook 密钥。
        print(f"::warning::Discord 日报推送失败({type(exc).__name__}),请检查 DISCORD_DAILY_WEBHOOK_URL")
        return
    print("Discord 日报推送完成。")


def build_translate_batch(cfg: Config, api_key, llm_batch=llm_translate_batch):
    """翻译 LLM 装配:优先 translate_*,留空沿用 llm_*;没配 base 或没 key 返回 None。"""
    base = cfg.translate_api_base or cfg.llm_api_base
    model = cfg.translate_model or cfg.llm_model
    if not (base and api_key):
        return None
    return lambda texts: llm_batch(texts, base, model, api_key=api_key)


def build_embedder(cfg: Config, api_key):
    """采集端 embedder:配了在线服务就用它(须与 web 查询同源,否则向量不可比),
    否则用进程内本地模型。配了服务却没 key 直接报错——静默用本地模型会往库里
    写入不同语义空间的向量,污染无法察觉。"""
    if not cfg.embedding_api_base:
        return Embedder(cfg.embedding_model)
    if not api_key:
        raise RuntimeError(
            f"已配置 embedding 服务 {cfg.embedding_api_base},但环境变量 "
            "EMBEDDING_API_KEY 未设置(Actions 需在仓库 Secrets 中添加)")
    return RemoteEmbedder(cfg.embedding_api_base, cfg.embedding_api_model,
                          api_key=api_key)


def main() -> None:
    cfg = load_config()
    embedder = build_embedder(cfg, get_embedding_api_key())
    # 配了公网可达的 LLM 就用它批量翻译;失败则描述保留英文
    key = get_translate_api_key() if cfg.translate_api_base else get_llm_api_key()
    translate_batch = build_translate_batch(cfg, key)
    if translate_batch:
        print(f"描述翻译使用 LLM: {cfg.translate_model or cfg.llm_model}")
    webhook_url = get_daily_webhook_url()
    if not webhook_url:
        print("未配置 DISCORD_DAILY_WEBHOOK_URL,跳过日报推送。")
    run(cfg, webhook_url, get_github_token(), embedder,
        translate_batch=translate_batch)


if __name__ == "__main__":
    main()
