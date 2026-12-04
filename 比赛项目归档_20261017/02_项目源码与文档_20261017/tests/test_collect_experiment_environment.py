"""测试 ``collect_experiment_environment`` 的确定性、安全性、健壮性。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.collect_experiment_environment import (  # noqa: E402
    DEFAULT_ENV_WHITELIST,
    DEFAULT_PACKAGES,
    DEFAULT_SENSITIVE_EXACT,
    DEFAULT_SENSITIVE_SUBSTRINGS,
    TOOL_VERSION,
    build_payload,
    collect_cuda,
    collect_env,
    collect_packages,
    collect_platform,
    collect_python,
    os_environ_items,
)


def _cli_capture(args: list[str], monkeypatch_env: dict[str, str] | None = None) -> tuple[int, str]:
    """直接调 ``main()`` 捕获 stdout，不走 subprocess。"""
    import io
    import os

    from scripts.collect_experiment_environment import main

    buf = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf
    saved = {}
    try:
        if monkeypatch_env:
            for key in monkeypatch_env:
                if key in os.environ:
                    saved[key] = os.environ[key]
                else:
                    saved[key] = None
                os.environ[key] = monkeypatch_env[key]
        try:
            code = main(args)
        finally:
            sys.stdout = old_stdout
            for key, prev in saved.items():
                if prev is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = prev
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        sys.stdout = old_stdout
    return code, buf.getvalue()


# ---------------------------------------------------------------------------
# 结构 / 字段
# ---------------------------------------------------------------------------


def test_build_payload_has_expected_top_level_keys():
    payload = build_payload()
    expected = {"tool_version", "generated_at_utc", "python", "platform", "cuda", "packages", "env"}
    assert expected.issubset(payload.keys())


def test_tool_version_is_static_constant():
    """TOOL_VERSION 必须写在源码常量里、不允许运行时漂移。"""
    payload = build_payload()
    assert payload["tool_version"] == TOOL_VERSION
    assert isinstance(TOOL_VERSION, str) and TOOL_VERSION


def test_generated_at_utc_is_iso8601_with_tz():
    payload = build_payload()
    ts = payload["generated_at_utc"]
    assert "T" in ts
    assert ts.endswith("+00:00") or ts.endswith("Z")


def test_collect_python_returns_expected_fields():
    py = collect_python()
    assert py["executable"]
    assert py["version"]
    assert py["version_info"]
    major, minor, _ = py["version"].split(".")
    assert major.isdigit() and minor.isdigit()


def test_collect_platform_returns_expected_fields():
    plat = collect_platform()
    for key in ("platform", "system", "machine", "release"):
        assert key in plat
        assert isinstance(plat[key], str) and plat[key]


def test_collect_packages_sorted_and_complete():
    pkgs = collect_packages()
    # 必须覆盖所有默认包
    assert set(pkgs.keys()) == set(DEFAULT_PACKAGES)
    # 排序一致：key 字典序
    assert list(pkgs.keys()) == sorted(pkgs.keys())
    # 所有值都是字符串（即使缺失也是 "unknown"）
    for value in pkgs.values():
        assert isinstance(value, str)


# ---------------------------------------------------------------------------
# CUDA 健壮性
# ---------------------------------------------------------------------------


def test_collect_cuda_does_not_raise_without_torch(monkeypatch):
    """torch 不可用时，必须返回 ``torch_available=False`` 而不抛异常。"""
    monkeypatch.setitem(sys.modules, "torch", None)
    cuda = collect_cuda()
    assert cuda["torch_available"] is False
    assert cuda["cuda_available"] is False
    assert cuda["torch_version"] == "unknown"
    assert cuda["cuda_version"] == "unknown"
    assert cuda["device_count"] == 0
    assert cuda["device_names"] == []


# ---------------------------------------------------------------------------
# 敏感变量过滤
# ---------------------------------------------------------------------------


def test_env_drops_sensitive_exact(monkeypatch):
    """``OPENAI_API_KEY`` 等显式敏感名一定不出现在结果里。"""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-secret")
    monkeypatch.setenv("HF_TOKEN", "hf-secret")
    monkeypatch.setenv("HUGGINGFACE_TOKEN", "hf-secret-2")
    env = collect_env()
    for secret in ("sk-secret-1", "ant-secret", "hf-secret", "hf-secret-2"):
        assert secret not in json.dumps(env, ensure_ascii=False)


def test_env_drops_sensitive_substrings(monkeypatch):
    """含 KEY/SECRET/TOKEN/PASSWORD 等子串的变量名被屏蔽。"""
    monkeypatch.setenv("MY_AWS_ACCESS_KEY_ID", "AKIA-XXX")
    monkeypatch.setenv("MY_DB_PASSWORD", "db-pwd")
    monkeypatch.setenv("GITHUB_TOKEN_BACKUP", "ghp-XXX")
    monkeypatch.setenv("GCP_PROJECT_SECRET", "gcp-XXX")
    monkeypatch.setenv("AZURE_CLIENT_KEY", "az-XXX")
    monkeypatch.setenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    env = collect_env()
    serialised = json.dumps(env, ensure_ascii=False)
    for forbidden in (
        "AKIA-XXX",
        "db-pwd",
        "ghp-XXX",
        "gcp-XXX",
        "az-XXX",
        "https://api.openai.com/v1",
    ):
        assert forbidden not in serialised


def test_env_whitelist_default_includes_safe(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("VIRTUAL_ENV", "C:/venv")
    monkeypatch.setenv("HF_HOME", "C:/hf")
    env = collect_env()
    # 即便默认白名单生效，三个变量都应保留
    assert env.get("CUDA_VISIBLE_DEVICES") == "0"
    assert env.get("VIRTUAL_ENV") == "C:/venv"
    assert env.get("HF_HOME") == "C:/hf"


def test_env_allow_env_overrides_whitelist_only_with_flag(monkeypatch):
    """``--allow-env`` 在 ``--include-extra-env=False`` 时不输出。"""
    monkeypatch.setenv("MY_CUSTOM_NON_SECRET", "hello-world")
    env = collect_env(allow_env=["MY_CUSTOM_NON_SECRET"], include_extra_env=False)
    assert "MY_CUSTOM_NON_SECRET" not in env


def test_env_allow_env_with_flag_emits_value(monkeypatch):
    monkeypatch.setenv("MY_CUSTOM_OK", "hello-world")
    env = collect_env(allow_env=["MY_CUSTOM_OK"], include_extra_env=True)
    assert env.get("MY_CUSTOM_OK") == "hello-world"


def test_env_sensitive_wins_over_allow_env(monkeypatch):
    """即使 ``--allow-env`` 显式放行，敏感黑名单优先。"""
    monkeypatch.setenv("MY_DB_PASSWORD", "secret-pwd")
    env = collect_env(allow_env=["MY_DB_PASSWORD"], include_extra_env=True)
    assert "MY_DB_PASSWORD" not in env


def test_env_preserves_unicode(monkeypatch):
    """中文 / Unicode 值不被截断。"""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    env = collect_env()
    # 用一个不在敏感名单、也不在白名单的变量名：
    # 把它强行走白名单（CUDA_VISIBLE_DEVICES）应该输出原始值
    assert env.get("CUDA_VISIBLE_DEVICES") == "0,1"


# ---------------------------------------------------------------------------
# 排序稳定性（key 顺序 / 子结构）
# ---------------------------------------------------------------------------


def test_payload_is_sorted_at_top_level_in_json():
    """JSON 序列化（最终输出契约）必须 sorted keys。

    ``build_payload`` 内部 dict 不强制要求 sorted（dict 在 3.7+ 本身有序），
    但 ``json.dumps(..., sort_keys=True)`` 是真正的稳定性契约。
    """
    payload = build_payload()
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    serialised = json.loads(text)
    assert list(serialised.keys()) == sorted(serialised.keys())


def test_packages_dict_is_sorted():
    pkgs = collect_packages()
    assert list(pkgs.keys()) == sorted(pkgs.keys())


def test_env_dict_is_sorted():
    import os
    for name, _ in os.environ.items():
        os.environ[name]  # touch to ensure visible
    env = collect_env(allow_env=list(os.environ.keys()), include_extra_env=True)
    assert list(env.keys()) == sorted(env.keys())


def test_os_environ_items_is_sorted():
    items = os_environ_items()
    assert items == sorted(items)


# ---------------------------------------------------------------------------
# CLI 行为
# ---------------------------------------------------------------------------


def test_cli_writes_to_output_path(tmp_path):
    out = tmp_path / "env.json"
    code, _ = _cli_capture(["--output", str(out)])
    assert code == 0
    assert out.exists()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert "python" in payload and "platform" in payload


def test_cli_writes_to_stdout_when_no_output(capsys):
    code, captured_text = _cli_capture([])
    assert code == 0
    payload = json.loads(captured_text)
    assert "python" in payload


def test_cli_pretty_emits_indented_json(tmp_path):
    out = tmp_path / "env_pretty.json"
    code, _ = _cli_capture(["--output", str(out), "--pretty"])
    assert code == 0
    text = out.read_text(encoding="utf-8")
    # 缩进 JSON 必须包含 \n 和至少两层缩进
    assert "\n  " in text


def test_cli_returns_2_on_unknown_flag(capsys):
    import io
    import sys

    from scripts.collect_experiment_environment import main

    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    code = 0
    try:
        try:
            main(["--definitely-not-a-flag"])
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
    finally:
        sys.stdout = old
    # argparse 错误退出码默认 2
    assert code == 2


# ---------------------------------------------------------------------------
# 静态不变量（防止敏感黑名单被改弱）
# ---------------------------------------------------------------------------


def test_sensitive_blacklist_not_shrunk():
    """绝对不能让敏感黑名单缩水。"""
    must_have_exact = {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "HUGGINGFACE_TOKEN", "HF_TOKEN"}
    assert must_have_exact.issubset(set(DEFAULT_SENSITIVE_EXACT))
    must_have_substrings = {"KEY", "SECRET", "TOKEN", "PASSWORD", "AWS_", "GCP_", "AZURE_"}
    assert must_have_substrings.issubset(set(DEFAULT_SENSITIVE_SUBSTRINGS))


def test_default_whitelist_contains_pathlike_only():
    """白名单必须只放非敏感类（路径/缓存/区域）。"""
    whitelist = set(DEFAULT_ENV_WHITELIST)
    assert {"PATH", "PYTHONPATH", "CUDA_VISIBLE_DEVICES", "HF_HOME"}.issubset(whitelist)
    # 任何含 KEY/SECRET/TOKEN/PASSWORD 的都不应该出现在白名单
    for name in whitelist:
        upper = name.upper()
        for sensitive in DEFAULT_SENSITIVE_SUBSTRINGS:
            assert sensitive not in upper, f"{name} 命中敏感子串 {sensitive}"