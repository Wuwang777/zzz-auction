"""Compose the application and run the command-line entry points."""

from argparse import ArgumentParser, SUPPRESS
import json
import logging
from logging.handlers import RotatingFileHandler
import sys
from functools import partial
from pathlib import Path

from . import settings as build_config
from .catalog import AssetError
from .vision.ocr import create_ocr_engine, enumerate_ocr_gpus
from .resources import load_resources
from .scanner import ScanWorker
from .settings import APP_VERSION, RULE_UPDATE_NOTE
from .storage import MatchStore
from .strategies import DEFAULT_STRATEGY_ID, load_strategies
from .valuation import ValuationEngine
from .vision import VisionAnalyzer
from .windows import is_admin


logger = logging.getLogger(__name__)


def _configure_logging(debug: bool = False, probe: bool = False, log_dir=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    level = logging.DEBUG if debug else logging.INFO
    stream = sys.stderr if probe else sys.stdout
    handlers = [logging.StreamHandler(stream)] if stream is not None else []
    if log_dir is not None:
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                log_dir / "app.log", maxBytes=2 * 1024**2, backupCount=2, encoding="utf-8"
            )
            file_handler.setLevel(logging.WARNING)
            handlers.append(file_handler)
        except OSError as error:
            if stream is not None:
                print(f"无法创建运行日志: {error}", file=stream)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)-5s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    for noisy in ("PIL", "urllib3", "RapidOCR", "rapidocr_onnxruntime"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def main(argv=None):
    parser = ArgumentParser(description="拍卖估值助手")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--conditional-dark-value", action="store_true", help=SUPPRESS)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--self-test", nargs="?", const="selftest.json", metavar="JSON")
    modes.add_argument("--probe", action="store_true", help="输出初始化与历史数据后退出")
    modes.add_argument("--replay", action="store_true", help="在界面中回放最近一局")
    args = parser.parse_args(argv)
    project_root = Path(__file__).resolve().parents[1]
    frozen = getattr(sys, "frozen", False)
    data_root = Path(sys.executable).resolve().parent if frozen else project_root
    _configure_logging(debug=args.debug, probe=args.probe, log_dir=data_root / "logs")
    if not (args.self_test or args.probe or args.replay) and not is_admin():
        msg = "请以管理员身份运行本程序。\n\n右键选择「以管理员身份运行」，或在管理员终端中启动。"
        logger.error("未检测到管理员权限，程序将自动退出。")
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, msg, "需要管理员权限", 0x30)
        except Exception:
            pass
        return 1
    resources_root = Path(getattr(sys, "_MEIPASS", project_root))
    logger.info(
        "启动拍卖估值助手 v%s (%s) | log_level=%s | data_root=%s",
        APP_VERSION,
        RULE_UPDATE_NOTE,
        "DEBUG" if args.debug else "INFO",
        data_root,
    )
    store = MatchStore(data_root / "logs")
    try:
        resources = load_resources(resources_root / "assets")
    except AssetError as error:
        logger.error("资源加载失败：%s", error)
        if not (args.self_test or args.probe):
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, str(error), "无法加载资源", 0x10)
        return 1
    logger.info(
        "资源加载完成 | 图鉴=%d 图标=%d 卡组=%d OCR模型=det+rec(ONNX, 无cls)",
        len(resources.items),
        len(resources.templates.icons),
        len(resources.templates.cards),
    )

    if args.self_test:
        logger.info("进入自测模式 -> %s", args.self_test)
        _self_test(resources, store, args.self_test)
        logger.info("自测完成")
        return 0

    from .web_data import detail_payload, load_history, ready_payload

    strategies = load_strategies(
        resources_root / "assets" / "strategies",
        data_root / "strategies",
    )
    saved_strategy = store.load_prefs().get("strategy_id") or DEFAULT_STRATEGY_ID
    engine = ValuationEngine(
        resources.items,
        store.iter_history,
        conditional_dark_value=False,
        strategies=strategies,
        strategy_id=saved_strategy,
    )
    if args.conditional_dark_value:
        logger.warning("已忽略旧版试验性暗格估值启动参数")
    logger.info(
        "估值策略：%s (%s) | 可用配置=%s",
        engine.strategy.name,
        engine.strategy_id,
        ", ".join(engine.strategies.keys()),
    )
    if args.probe:
        events = [ready_payload([], store, engine), {"type": "history", "rows": load_history(store)}]
        latest = next(reversed(list(store.iter_matches())), None)
        if latest:
            match_id, record = latest
            events.append({"type": "detail", "id": match_id, "data": detail_payload(record)})
        for event in (*events, {"type": "bye"}):
            print(json.dumps(event, ensure_ascii=False))
        return 0

    from .desktop import Desktop
    from .windows import WindowsCapture, configure_dpi_awareness, enumerate_dxgi_gpus

    configure_dpi_awareness()
    adapters = []
    worker = None
    if not args.replay:
        try:
            adapters = enumerate_ocr_gpus(enumerate_dxgi_gpus())
        except Exception:
            logger.exception("GPU 枚举失败，使用 CPU")
        worker = ScanWorker(
            WindowsCapture,
            partial(create_ocr_engine, resources.models, gpu_list=adapters),
            VisionAnalyzer(resources.templates),
            engine,
            store,
        )
    Desktop(resources_root / "ui", data_root, store, engine, adapters, worker).run()
    logger.info("程序已退出")
    return 0


def _self_test(resources, store, out_p):
    create_ocr_engine(resources.models, "cpu")
    eng = ValuationEngine(resources.items, store.iter_history)
    vip_lobby_adv = eng.advise(
        {"stage": "lobby", "lobby_tier": "vip"}, [], agent_mode="miyabi", tier="vip"
    )
    vip_buy_adv = eng.advise(
        {
            "stage": "buy",
            "clues": [
                {"text": "随机显示1件藏品的轮廓", "price": 6000, "bought": False}
            ],
            "board": {"items": [], "revealed_cells": 0, "unknown_cells": 120},
        },
        [],
        agent_mode="miyabi",
        tier="vip",
    )
    vip_fbid_adv = eng.advise(
        {
            "stage": "final_bid",
            "bid_step": 500000,
            "bids": [600000],
            "board": {"items": [], "revealed_cells": 0, "unknown_cells": 120},
        },
        [],
        agent_mode="miyabi",
        tier="vip",
    )
    gen_lobby_adv = eng.advise(
        {"stage": "lobby", "lobby_tier": "mid", "lobby_agent": "general"},
        [],
        agent_mode="general",
        tier="mid",
    )
    mid_buy_adv = eng.advise(
        {
            "stage": "buy",
            "clues": [
                {
                    "text": "所有藏品占格每格的均价为？",
                    "price": 3000,
                    "bought": False,
                }
            ],
            "board": {"items": [], "revealed_cells": 0, "unknown_cells": 120},
        },
        [],
        agent_mode="miyabi",
        tier="mid",
    )
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(
            dict(
                ok=True,
                version=APP_VERSION,
                rule_updated=RULE_UPDATE_NOTE,
                frozen=bool(getattr(sys, "frozen", False)),
                mid_only=bool(build_config.MID_ONLY),
                icons=len(resources.templates.icons),
                card_groups=len(resources.templates.cards),
                items=len(eng.all_items),
                vip_lobby_head=vip_lobby_adv["headline"],
                vip_buy_head=vip_buy_adv["headline"],
                vip_fbid_head=vip_fbid_adv["headline"],
                gen_lobby_head=gen_lobby_adv["headline"],
                mid_buy_head=mid_buy_adv["headline"],
            ),
            f,
            ensure_ascii=False,
            indent=2,
        )
