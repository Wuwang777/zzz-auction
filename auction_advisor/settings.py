"""Application edition and scan preferences."""

MID_ONLY = False

APP_VERSION = "1.1"
RULE_UPDATE_NOTE = "规则更新于2026年12月5号"

# 终拍抢价窗口（秒）：视觉/会话层判断是否需要高频探测的唯一阈值。
FINAL_BID_SNIPE_SECONDS = 5

SETTLEMENT_STABLE_SECONDS = 3.0
SETTLEMENT_MAX_SAMPLE_GAP = 1.5

RISK_PRESETS = {
    "conservative": {
        "short": "稳健",
        "menu": "稳健防亏（新贵容亏15万 / 富豪P25控险）",
    },
    "neutral": {
        "short": "中性",
        "menu": "中性估价（预估仓位 - 已投资）",
    },
    "aggressive": {
        "short": "激进",
        "menu": "激进博包（新贵容亏40~50万 / 富豪P50抢包）",
    },
}
OCR_CPU_THREADS = 4
OCR_GPU_HELPER_THREADS = 2

SCAN_TIMING = {
    "idle_period": 1.8,
    "active_period": 0.45,
    "bid_period": 0.30,
    "final_window_period": 0.20,
    "min_pause": 0.025,
    "static_win": 3.2,
}
