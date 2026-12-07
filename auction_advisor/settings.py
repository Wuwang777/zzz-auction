"""Application edition and scan preferences."""

MID_ONLY = False

APP_VERSION = "1.1"
RULE_UPDATE_NOTE = "规则更新于2026年12月5号"

# 终拍抢价窗口（秒）：视觉/会话层判断是否需要高频探测的唯一阈值。
FINAL_BID_SNIPE_SECONDS = 5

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
    "sleep_idle": 1.8,
    "sleep_buy": 1.15,
    "sleep_bid": 0.8,
    "static_win": 3.2,
}
