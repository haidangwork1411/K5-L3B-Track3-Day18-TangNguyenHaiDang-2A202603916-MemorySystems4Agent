from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def make_config(tmp_path: Path):
    return replace(load_config(tmp_path), state_dir=tmp_path / "profiles_state",
                   compact_threshold_tokens=80, compact_keep_messages=2)


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    store.write_text("first", "Cần Thơ; Cần Thơ")
    store.write_text("second", "Hội An")
    assert store.edit_text("first", "Cần Thơ", "Vinh")
    assert store.read_text("first") == "Vinh; Cần Thơ"
    assert not store.edit_text("first", "không có", "x")
    assert store.read_text("second") == "Hội An"
    assert store.file_size("first") == len("Vinh; Cần Thơ".encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=60, keep_messages=2)
    manager.append("a", "user", "Mình tên là Hải Yến.")
    for index in range(12):
        manager.append("a", "user", "Bối cảnh kỹ thuật. " * 20 + str(index))
    ctx = manager.context("a")
    assert ctx["compactions"] >= 2
    assert "Hải Yến".casefold() in ctx["summary"].casefold()
    assert ctx["messages"][-1]["content"].endswith("11")
    assert manager.compaction_count("b") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for agent in (baseline, advanced):
        agent.reply("first", "old", "Mình tên là Bảo Ngân.")
    assert "Bảo Ngân" not in baseline.reply("first", "new", "Mình tên gì?")["response"]
    restarted = AdvancedAgent(config, force_offline=True)
    assert "Bảo Ngân" in restarted.reply("first", "new", "Mình tên gì?")["response"]
    assert "Bảo Ngân" not in restarted.reply("second", "new", "Mình tên gì?")["response"]


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for index in range(30):
        message = ("Một đoạn bối cảnh dài về thiết kế phần mềm. " * 8) + str(index)
        baseline.reply("user", "thread", message)
        advanced.reply("user", "thread", message)
    assert advanced.compaction_count("thread") > 0
    assert 0 < advanced.prompt_token_usage("thread") < baseline.prompt_token_usage("thread")


def test_confidence_threshold_changes_profile_updates(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    careful = AdvancedAgent(config, force_offline=True)
    careful.reply("user", "one", "Có lẽ mình tên là Thanh Hà.")
    assert "Thanh Hà" not in careful.profile_store.read_text("user")
    careful.reply("user", "one", "Mình tên là Thanh Hà.")
    assert "Thanh Hà" in careful.profile_store.read_text("user")
    permissive = AdvancedAgent(replace(config, confidence_threshold=0.3), force_offline=True)
    permissive.reply("other", "one", "Có lẽ mình tên là Thanh Hà.")
    assert "Thanh Hà" in permissive.profile_store.read_text("other")


def test_decay_prioritizes_recent_and_protects_important_fields(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    clock = [0.0]
    agent.enable_memory_decay(10, clock=lambda: clock[0], important_fields={"name"})
    agent.reply("u", "a", "Mình tên là Mai Phương. Mình đang sống ở Quy Nhơn.")
    clock[0] = 100.0
    agent.reply("u", "a", "Mình làm data engineer.")
    answer = agent.reply("u", "new", "Nhắc lại thông tin của mình?")["response"]
    assert answer.index("name:") < answer.index("profession:") < answer.index("location:")
    assert "Quy Nhơn" in agent.profile_store.read_text("u")
    no_decay = AdvancedAgent(agent.config, force_offline=True)
    ordinary = no_decay.reply("u", "new", "Nhắc lại thông tin của mình?")["response"]
    assert ordinary.index("location:") < ordinary.index("profession:")
    assert "Quy Nhơn" in ordinary and "Quy Nhơn" in answer
    assert no_decay.memory_file_size("u") == agent.memory_file_size("u")


def test_live_provider_wiring_with_fake_model(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    import agent_advanced
    import agent_baseline

    class FakeModel:
        def invoke(self, messages):
            assert messages[-1][0] == "user"
            return SimpleNamespace(content="Đáp án mô phỏng", usage_metadata={"input_tokens": 7})

    monkeypatch.setattr(agent_baseline, "build_chat_model", lambda config: FakeModel())
    monkeypatch.setattr(agent_advanced, "build_chat_model", lambda config: FakeModel())
    config = replace(make_config(tmp_path), live_mode=True)
    for cls in (BaselineAgent, AdvancedAgent):
        live = cls(config, force_offline=False)
        response = live.reply("user", "thread", "Xin chào")
        assert response["mode"] == "live"
        assert response["response"] == "Đáp án mô phỏng"
        assert response["usage_metadata"]["input_tokens"] == 7
        offline = cls(config, force_offline=True)
        assert offline.reply("user", "thread", "Xin chào")["mode"] == "offline"


def test_profile_ignores_requests_and_generic_verbs(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("u", "a", "Mình tên là Hà My. Mình đang sống ở Hải Phòng. Mình làm giáo viên.")
    agent.reply("u", "a", "Thông tin nơi ở đã thay đổi.")
    agent.reply("u", "a", "Cách làm người dùng hài lòng là cần thiết.")
    agent.reply("u", "a", "Nhắc lại sở thích của mình.")
    agent.reply("u", "a", "Mình không còn ở Hải Phòng, giờ mình chuyển sang sống ở Đà Lạt.")
    answer = agent.reply("u", "fresh", "Mình sống ở đâu và làm nghề gì?")["response"]
    assert "Đà Lạt" in answer and "giáo viên" in answer
    assert "Hải Phòng" not in answer and "đã thay đổi" not in answer


def test_live_failure_rolls_back_profile_and_thread(tmp_path: Path, monkeypatch) -> None:
    import agent_advanced
    import agent_baseline
    class BrokenModel:
        def invoke(self, messages):
            raise RuntimeError("provider failed")
    monkeypatch.setattr(agent_advanced, "build_chat_model", lambda config: BrokenModel())
    config = replace(make_config(tmp_path), live_mode=True)
    agent = AdvancedAgent(config, force_offline=False)
    with pytest.raises(RuntimeError, match="Live provider request failed"):
        agent.reply("u", "a", "Mình tên là Hương Mai.")
    assert agent.profile_store.read_text("u") == ""
    assert agent.compact_memory.state == {}
    assert agent.token_usage("a") == agent.prompt_token_usage("a") == 0
    monkeypatch.setattr(agent_baseline, "build_chat_model", lambda config: BrokenModel())
    baseline = BaselineAgent(config, force_offline=False)
    with pytest.raises(RuntimeError, match="Live provider request failed"):
        baseline.reply("u", "a", "Xin chào.")
    assert baseline.sessions == {}


def test_decay_access_frequency_and_user_isolation(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    clock = [0.0]
    agent.enable_memory_decay(10, clock=lambda: clock[0], important_fields={"name"})
    agent.reply("a", "one", "Mình tên là Minh Anh. Mình thích đọc sách. Đồ uống yêu thích là trà.")
    agent.reply("b", "one", "Mình tên là Hạnh Nhi. Mình thích âm nhạc.")
    for _ in range(3):
        agent.reply("a", "recall", "Sở thích của mình là gì?")
    clock[0] = 10.0
    answer = agent.reply("a", "new", "Nhắc lại thông tin của mình?")["response"]
    assert answer.index("name:") < answer.index("interests:") < answer.index("favorite_drink:")
    assert "âm nhạc" not in answer
    assert agent._decay_metadata[("a", "interests")][1] > agent._decay_metadata[("b", "interests")][1]


def test_live_usage_tracker_handles_missing_fields() -> None:
    from benchmark import UsageTracker
    class Fake:
        def reply(self, user_id, thread_id, message):
            return {"response": "ok", "mode": "live", "usage_metadata": {"input_tokens": 8}}
    tracker = UsageTracker(Fake())
    tracker.reply("u", "t", "hello")
    assert (tracker.requests, tracker.input_tokens, tracker.output_tokens, tracker.usage_missing) == (1, 8, 0, 1)
    class OfflineFake:
        def reply(self, user_id, thread_id, message):
            return {"response": "offline", "mode": "offline"}
    with pytest.raises(RuntimeError, match="offline fallback"):
        UsageTracker(OfflineFake()).reply("u", "t", "hello")


def test_location_correction_does_not_include_superseded_location(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("u", "old", "Mình đang sống ở Vinh.")
    agent.reply("u", "old", "Mình đang ở Cần Thơ trong giai đoạn này dù trước đó có nhắc Vinh.")
    answer = agent.reply("u", "fresh", "Mình đang ở đâu?")["response"]
    assert "Cần Thơ" in answer and "Vinh" not in answer


def test_confidence_allows_correction_but_rejects_question_and_noise(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("u", "t", "Mình đang sống ở Buôn Ma Thuột.")
    agent.reply("u", "t", "Mình có sống ở Vũng Tàu không?")
    agent.reply("u", "t", "Vũng Tàu chỉ là nơi đi họp, mình không sống ở đó.")
    assert "Buôn Ma Thuột" in agent.profile_store.read_text("u")
    agent.reply("u", "t", "Mình không còn ở Buôn Ma Thuột, giờ mình chuyển sang sống ở Vinh.")
    profile = agent.profile_store.read_text("u")
    assert "Vinh" in profile and "Buôn Ma Thuột" not in profile and "Vũng Tàu" not in profile


def test_selective_recall_single_multiple_unknown_and_isolation(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("a", "one", "Mình tên là Khánh Linh. Mình đang sống ở Hải Phòng. Mình làm bác sĩ.")
    agent.reply("a", "one", "Mình thích vẽ tranh, âm nhạc. Đồ uống yêu thích là trà.")
    agent.reply("b", "one", "Mình tên là Bảo An. Mình đang sống ở Vinh.")
    restarted = AdvancedAgent(config, force_offline=True)
    one = restarted.reply("a", "fresh", "Mình tên gì?")["response"]
    assert "Khánh Linh" in one
    assert all(value not in one for value in ("Hải Phòng", "bác sĩ", "trà", "Bảo An"))
    multiple = restarted.reply("a", "fresh2", "Mình ở đâu và làm nghề gì?")["response"]
    assert "Hải Phòng" in multiple and "bác sĩ" in multiple
    assert "Khánh Linh" not in multiple and "trà" not in multiple
    interests = restarted.reply("a", "fresh3", "Sở thích của mình là gì?")["response"]
    assert "vẽ tranh" in interests and "âm nhạc" in interests and "trà" not in interests
    unknown = restarted.reply("a", "fresh4", "Món ăn yêu thích của mình là gì?")["response"]
    assert "Chưa biết" in unknown and "trà" not in unknown and "Khánh Linh" not in unknown


def test_selective_recall_keeps_corrected_fact_and_thread_memory(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("a", "one", "Mình đang sống ở Vinh. Mình làm giáo viên.")
    agent.reply("a", "one", "Mình không còn ở Vinh, giờ mình chuyển sang sống ở Huế.")
    answer = agent.reply("a", "one", "Mình sống ở đâu?")["response"]
    assert "Huế" in answer and "Vinh" not in answer and "giáo viên" not in answer
    stranger = agent.reply("b", "one", "Mình sống ở đâu?")["response"]
    assert "Huế" not in stranger


def test_selective_style_profession_and_unsupported_question(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("a", "old", "Mình tên là Mai Linh. Mình làm bác sĩ. Mình muốn bạn trả lời ngắn gọn.")
    style = agent.reply("a", "one", "Mình thích cách trả lời thế nào?")["response"]
    assert "ngắn gọn" in style and "bác sĩ" not in style and "Mai Linh" not in style
    profession = agent.reply("a", "two", "Mình làm gì?")["response"]
    assert "bác sĩ" in profession and "Mai Linh" not in profession
    unknown = agent.reply("a", "three", "Mình sinh năm nào?")["response"]
    assert "chưa có thông tin" in unknown and "Mai Linh" not in unknown and "bác sĩ" not in unknown
