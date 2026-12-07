"""Full 12-agent roster, OCR identification, skill IDs, and side-channel evidence parsing."""

import re

from .catalog import CATEGORIES


# All 12 auction agents (top-3 priority first, followed by remaining 9 from auction-data-3.4.json)
AGENT_NAMES = {
    "miyabi": "星见雅",
    "nangong_yu": "南宫羽",
    "wanzhou": "挽昼",
    "remiel": "蕾米埃尔",
    "kafka": "卡芙卡",
    "ellen": "艾莲",
    "ye_shunguang": "叶瞬光",
    "nicole": "妮可",
    "vivian": "薇薇安",
    "pelois": "佩洛伊斯",
    "severian": "赛维里安",
    "fioni": "菲欧妮",
}

# Agent skill IDs matching auction-data-3.4.json
AGENT_SKILL_IDS = {
    "nicole": 1,        # 轮廓透视
    "miyabi": 2,        # 逐级揭示
    "ellen": 3,         # 收藏揭示
    "vivian": 4,        # 线索窃取
    "ye_shunguang": 5,  # 品类揭示
    "severian": 6,      # 额外揭示
    "pelois": 7,        # 免费线索
    "remiel": 8,        # 品质全显
    "wanzhou": 9,       # 高阶线索
    "kafka": 10,        # Z级检测
    "fioni": 11,        # 额外线索
    "nangong_yu": 12,   # 贵重检测
}

AGENT_SKILL_TIPS = {
    "nicole": "先利用已知品类与品质，第4回合自动补轮廓",
    "miyabi": "低品质会逐轮揭示，付费信息优先补 S/Z 价值",
    "ellen": "先确认收藏件数，再看收藏均价或总值",
    "vivian": "第2、3轮拿到窃取结果后，重估下一条线索",
    "ye_shunguang": "三个不重复品类会自动揭示，优先补未揭示品类总价或均价",
    "severian": "拍得线索会多揭两件完整信息，比较竞价和新增信息价值",
    "pelois": "全局有三次额外免费购买，优先补齐件数与均价",
    "remiel": "第4轮全场品质揭晓，留币补单价和高品质总值",
    "wanzhou": "个人线索全4星及以上，优先配对件数与均价/总价",
    "kafka": "首轮获知Z级件数，Z=0跳过Z线索，Z>0优先查Z总价或均价",
    "fioni": "首轮可额外买1条、抢拍额外得2条随机线索，注意计入成本",
    "nangong_yu": "珠宝与收藏全轮廓首轮已显，优先补对应品质、均价或总价",
}

DEFAULT_AGENT = "miyabi"
NANGONG_PRECIOUS_CATS = frozenset(("收藏纪念", "珠宝饰品"))
ELLEN_COLLECTION_CAT = "收藏纪念"


def identify_agent(text):
    compact = re.sub(r"\s+", "", text or "").upper().replace("級", "级")
    if not compact:
        return None
    for agent, name in AGENT_NAMES.items():
        if name in compact:
            return agent
    if "逐级揭示" in compact or "特对空六课" in compact or re.search(r"依次显示全部C级", compact):
        return "miyabi"
    if "贵重检测" in compact or "妄想天使" in compact or re.search(r"珠宝饰品类?与收藏纪念类?.*轮廓", compact):
        return "nangong_yu"
    if "高阶线索" in compact or "罗斯凯利法" in compact or re.search(r"只会刷新4星及以上", compact):
        return "wanzhou"
    if "品质全显" in compact or "达识结社" in compact or re.search(r"第4回合开始时.*显示全部藏品的品质", compact):
        return "remiel"
    if "Z级检测" in compact or "未明界域" in compact or re.search(r"获知Z级藏品的数量", compact):
        return "kafka"
    if "收藏揭示" in compact or "维多利亚家政" in compact or re.search(r"获知收藏纪念类藏品的总数量", compact):
        return "ellen"
    if "品类揭示" in compact or "云省山" in compact or "云岿山" in compact or re.search(r"三次选择的品类不重复", compact):
        return "ye_shunguang"
    if "轮廓透视" in compact or "狡兔屋" in compact or re.search(r"显示所有品质已知藏品的轮廓", compact):
        return "nicole"
    if "线索窃取" in compact or "反舌鸟" in compact or re.search(r"随机获得一位其他玩家的一条线索", compact):
        return "vivian"
    if "免费线索" in compact or "法厄同" in compact or re.search(r"免费额外选购3条线索", compact):
        return "pelois"
    if "额外揭示" in compact or "治安局" in compact or re.search(r"每次拍得线索时.*额外随机显示2件", compact):
        return "severian"
    if "额外线索" in compact or "坎卜斯黑枝" in compact or re.search(r"成功发起抢拍时.*额外获得2条", compact):
        return "fioni"
    return None


def read_skill_evidence(agent, lines):
    """Parse explicit OCR skill side-channel messages for agents whose skill emits text clues."""
    if not agent or not lines:
        return {}
    joined = "\n".join(str(x) for x in lines if x)
    compact = re.sub(r"\s+", "", joined).replace("級", "级").replace("乙级", "Z级")
    out = {}

    if agent == "kafka":
        m = re.search(r"Z级藏品(?:的)?(?:总)?数量(?:为|[:：])([0-9Oo])件?", compact)
        if m:
            raw_n = "0" if m.group(1) in ("O", "o") else m.group(1)
            n = int(raw_n)
            if 0 <= n <= 5:
                out["z_count"] = n
                out.setdefault("synthetic_clues", []).append(f"所有Z级藏品的总数量为{n}件。")

    elif agent == "ellen":
        m = re.search(r"收藏纪念类?(?:藏品)?(?:的)?(?:总)?数量(?:为|[:：])(\d{1,2})件?", compact)
        if m:
            n = int(m.group(1))
            if 0 <= n <= 30:
                out["collection_count"] = n

    elif agent == "ye_shunguang":
        cats = []
        for cat in CATEGORIES:
            if re.search(rf"(?:已揭示|选择|品类揭示).*{cat}", compact):
                cats.append(cat)
        if cats:
            out["revealed_cats"] = cats
            for cat in cats:
                out.setdefault("synthetic_clues", []).append(
                    f"已揭示{cat}品类下全部藏品的品质与轮廓"
                )

    elif agent == "nicole":
        cats = []
        for cat in CATEGORIES:
            if re.search(rf"(?:已揭示|选择|轮廓透视).*{cat}", compact):
                cats.append(cat)
        if cats:
            out["revealed_rc_cats"] = cats
            for cat in cats:
                out.setdefault("synthetic_clues", []).append(
                    f"已揭示{cat}品类下全部藏品的品质与品类"
                )

    return out
