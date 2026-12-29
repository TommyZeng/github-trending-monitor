import json
import os
from unittest.mock import Mock
import numpy as np
from ghtrend import collect, store
from ghtrend.config import Config


class _DummyEmbedder:
    def encode(self, texts):
        return np.array([[float(len(t)), 1.0] for t in texts], dtype=np.float32)


def test_run_collects_dedups_and_notifies(tmp_path):
    cfg = Config(daily_top_n=2, data_dir=str(tmp_path))
    sent = {}

    def fake_fetcher(since, language=None, session=None):
        # a/x 今日新增更多(200>10),尽管总 star 更少
        return [{"full_name": "a/x", "url": "u", "stars_today": 200},
                {"full_name": "b/y", "url": "u", "stars_today": 10}]

    def fake_enricher(full_name, token=None, session=None):
        stars = {"a/x": 50, "b/y": 99}[full_name]
        return {"full_name": full_name, "url": f"https://github.com/{full_name}",
                "description": "d", "stars": stars, "language": "Python",
                "topics": ["ai"], "readme_excerpt": "r"}

    def fake_notifier(webhook_url, projects, title, session=None):
        sent["title"] = title
        sent["names"] = [p["full_name"] for p in projects]

    collect.run(cfg, "https://hook", "tok", _DummyEmbedder(), today="2026-06-02",
                fetcher=fake_fetcher, enricher=fake_enricher, notifier=fake_notifier,
                translate_batch=lambda texts: [f"[zh]{t}" for t in texts])

    projects, embs = store.load(str(tmp_path))
    assert len(projects) == 2
    assert embs.shape[0] == 2
    # 推送按「今日新增 star」降序:a/x(200) 在 b/y(10) 之前,即便 a/x 总 star 更少
    assert sent["names"] == ["a/x", "b/y"]
    assert all(p["stars_today"] in (200, 10) for p in projects)  # 持久化了今日增量
    assert "2026-06-02" in sent["title"]
    # 每个项目都写入了中文描述
    assert all(p["description_zh"] == "[zh]d" for p in projects)


def test_run_skips_failed_enrichment(tmp_path):
    cfg = Config(data_dir=str(tmp_path))

    def fake_fetcher(since, language=None, session=None):
        return [{"full_name": "a/x", "url": "u"}, {"full_name": "bad/repo", "url": "u"}]

    def fake_enricher(full_name, token=None, session=None):
        return None if full_name == "bad/repo" else {
            "full_name": full_name, "url": "u", "description": "d", "stars": 1,
            "language": "Go", "topics": [], "readme_excerpt": ""}

    collect.run(cfg, "https://hook", None, _DummyEmbedder(), today="2026-06-02",
                fetcher=fake_fetcher, enricher=fake_enricher,
                notifier=lambda *a, **k: None)

    projects, _ = store.load(str(tmp_path))
    assert [p["full_name"] for p in projects] == ["a/x"]


def _mini_fetch_enrich():
    def fake_fetcher(since, language=None, session=None):
        return [{"full_name": "a/x", "url": "u", "stars_today": 5}]
    def fake_enricher(full_name, token=None, session=None):
        return {"full_name": full_name, "url": "u", "description": "A fast tool",
                "stars": 1, "language": "Go", "topics": [], "readme_excerpt": ""}
    return fake_fetcher, fake_enricher


def test_run_prefers_batch_translator(tmp_path):
    cfg = Config(data_dir=str(tmp_path))
    fetcher, enricher = _mini_fetch_enrich()
    collect.run(cfg, "https://hook", None, _DummyEmbedder(), today="2026-07-02",
                fetcher=fetcher, enricher=enricher, notifier=lambda *a, **k: None,
                translate_batch=lambda texts: ["[llm]" + t for t in texts])
    projects, _ = store.load(str(tmp_path))
    assert projects[0]["description_zh"] == "[llm]A fast tool"


def test_run_keeps_original_when_batch_fails(tmp_path):
    cfg = Config(data_dir=str(tmp_path))
    fetcher, enricher = _mini_fetch_enrich()
    collect.run(cfg, "https://hook", None, _DummyEmbedder(), today="2026-07-02",
                fetcher=fetcher, enricher=enricher, notifier=lambda *a, **k: None,
                translate_batch=lambda texts: None)   # LLM 挂了
    projects, _ = store.load(str(tmp_path))
    assert projects[0]["description_zh"] == "A fast tool"   # 保留英文原文


def test_build_translate_batch_prefers_translate_config():
    cfg = Config(translate_api_base="https://t.example/v1", translate_model="mt",
                 llm_api_base="https://llm.example/v1", llm_model="ml")
    calls = {}
    def fake_llm_batch(texts, base, model, api_key=None):
        calls.update(base=base, model=model, api_key=api_key)
        return ["译"]
    fn = collect.build_translate_batch(cfg, "key-t", llm_batch=fake_llm_batch)
    assert fn(["x"]) == ["译"]
    assert calls == {"base": "https://t.example/v1", "model": "mt", "api_key": "key-t"}


def test_build_translate_batch_falls_back_to_llm_config():
    cfg = Config(llm_api_base="https://llm.example/v1", llm_model="ml")
    calls = {}
    def fake_llm_batch(texts, base, model, api_key=None):
        calls.update(base=base, model=model)
        return ["译"]
    fn = collect.build_translate_batch(cfg, "k", llm_batch=fake_llm_batch)
    fn(["x"])
    assert calls == {"base": "https://llm.example/v1", "model": "ml"}


def test_build_translate_batch_none_without_base_or_key():
    assert collect.build_translate_batch(Config(), "k") is None          # 没配 base
    assert collect.build_translate_batch(
        Config(translate_api_base="https://t.example/v1"), None) is None  # 没 key


def test_run_warns_when_llm_translation_fails(tmp_path, capsys):
    # LLM 翻译失败必须在日志留痕,否则降级会静默持续数周无人察觉
    cfg = Config(data_dir=str(tmp_path))
    fetcher, enricher = _mini_fetch_enrich()
    collect.run(cfg, "https://hook", None, _DummyEmbedder(), today="2026-09-01",
                fetcher=fetcher, enricher=enricher, notifier=lambda *a, **k: None,
                translate_batch=lambda texts: None)
    out = capsys.readouterr().out
    assert "LLM 翻译失败" in out


def test_run_warns_when_descriptions_left_untranslated(tmp_path, capsys):
    # 两层翻译都失败(译文=原文)时,要统计并告警
    cfg = Config(data_dir=str(tmp_path))
    fetcher, enricher = _mini_fetch_enrich()
    collect.run(cfg, "https://hook", None, _DummyEmbedder(), today="2026-09-01",
                fetcher=fetcher, enricher=enricher, notifier=lambda *a, **k: None,
                translate_batch=lambda texts: None)
    out = capsys.readouterr().out
    assert "未能翻译" in out


def test_build_embedder_uses_remote_when_configured():
    # 云端采集必须与 web 查询用同一 embedding 服务,否则向量不同源、搜索失效
    cfg = Config(embedding_api_base="https://svc/v1", embedding_api_model="qwen3.7-text-embedding")
    em = collect.build_embedder(cfg, "key-e")
    assert em.api_base == "https://svc/v1"
    assert em.model == "qwen3.7-text-embedding"
    assert em.api_key == "key-e"


def test_build_embedder_falls_back_to_local_model():
    cfg = Config(embedding_model="BAAI/bge-m3")     # 未配在线服务
    em = collect.build_embedder(cfg, None)
    assert em.model_name == "BAAI/bge-m3"


def test_build_embedder_requires_key_when_remote():
    # 配了在线服务却没 key:必须报错而非静默用本地模型(会产生不同源向量污染库)
    cfg = Config(embedding_api_base="https://svc/v1")
    try:
        collect.build_embedder(cfg, None)
    except RuntimeError as e:
        assert "EMBEDDING_API_KEY" in str(e)
    else:
        raise AssertionError("应抛出 RuntimeError")


def test_run_skips_push_when_notifier_none(tmp_path):
    # 显式关闭通知时仍应入库
    cfg = Config(data_dir=str(tmp_path))
    fetcher, enricher = _mini_fetch_enrich()
    collect.run(cfg, "https://hook", None, _DummyEmbedder(), today="2026-10-30",
                fetcher=fetcher, enricher=enricher, notifier=None)
    projects, _ = store.load(str(tmp_path))
    assert len(projects) == 1                       # 采集照常入库


def test_main_sends_daily_top_10_only_to_daily_webhook(tmp_path, monkeypatch):
    cfg = Config(data_dir=str(tmp_path))
    _, enrich = _mini_fetch_enrich()
    run = collect.run
    post = Mock()

    def fetch(since, language):
        assert since == "daily"
        return [{"full_name": f"org/r{i}", "stars_today": i} for i in range(1, 13)]

    def offline_run(*args, **kwargs):
        return run(*args, **kwargs, fetcher=fetch, enricher=enrich)

    monkeypatch.setattr(collect, "load_config", lambda: cfg)
    monkeypatch.setattr(collect, "build_embedder", lambda *_: _DummyEmbedder())
    monkeypatch.setattr(collect, "run", offline_run)
    monkeypatch.setattr("ghtrend.discord_notifier.requests.post", post)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://weekly.invalid")
    monkeypatch.setenv("DISCORD_DAILY_WEBHOOK_URL", "https://daily.invalid")
    collect.main()
    post.assert_called_once()
    assert post.call_args.args[0] == "https://daily.invalid"
    embeds = post.call_args.kwargs["json"]["embeds"]
    assert [p["title"] for p in embeds] == [f"org/r{i}" for i in range(12, 2, -1)]
    assert len(store.load(cfg.data_dir)[0]) == 12

    monkeypatch.delenv("DISCORD_DAILY_WEBHOOK_URL")
    collect.main()
    post.assert_called_once()


def test_daily_webhook_failure_preserves_collection(tmp_path, capsys):
    cfg = Config(data_dir=str(tmp_path))
    fetch, enrich = _mini_fetch_enrich()

    def fail(url, top, title):
        raise TimeoutError(url)

    collect.run(cfg, "https://daily.invalid/secret", None, _DummyEmbedder(),
                fetcher=fetch, enricher=enrich, notifier=fail)
    assert len(store.load(cfg.data_dir)[0]) == 1
    out = capsys.readouterr().out
    assert "日报推送失败" in out
    assert "daily.invalid" not in out
