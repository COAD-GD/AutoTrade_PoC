"""
全自动炒股 PoC (概念验证) 主控脚本
架构: 感知 (Data Ingestion) -> 推理 (LLM Brain / Qwen3.5) -> 行动 (UI Adapter)
"""

import json
import logging
import os
import sys
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import akshare as ak
import pandas as pd
from dotenv import load_dotenv, find_dotenv
from openai import OpenAI  # 使用 OpenAI 兼容协议访问 DashScope (Qwen)

try:
    import openclaw  # 假设的 OpenClaw SDK
except ImportError:
    openclaw = None


# ============================================================
# 路径与全局配置
# ============================================================
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

LOG_DIR = PROJECT_ROOT / "logs"
SCREENSHOT_DIR = PROJECT_ROOT / "screenshots"
DATA_DIR = PROJECT_ROOT / "data"
for _d in (LOG_DIR, SCREENSHOT_DIR, DATA_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# 优先加载项目根目录 / src 目录下的 .env
_env_path = find_dotenv(usecwd=True) or str(PROJECT_ROOT / ".env")
if not Path(_env_path).exists():
    _env_path = str(SRC_DIR / ".env")
load_dotenv(_env_path)

# ============================================================
# 日志：控制台 + 文件
# ============================================================
_log_file = LOG_DIR / f"trader_{datetime.now().strftime('%Y%m%d')}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(_log_file, encoding="utf-8"),
    ],
)
logger = logging.getLogger("AutoTraderPoC")

# 风控硬阈值
MAX_SINGLE_ORDER_AMOUNT = 50_000.0  # 单笔交易金额上限 (元)


class TradingError(Exception):
    """交易流程相关的业务异常基类。"""


class RiskControlError(TradingError):
    """风控拦截异常。"""


class BrainDecisionError(TradingError):
    """大模型决策输出异常。"""


class AdapterExecutionError(TradingError):
    """UI 执行层异常。"""


# ============================================================
# 模块一：行情数据接入层 (Data Ingestion)
# ============================================================
class MarketDataFetcher:
    """基于 akshare 的 A 股日 K 线数据获取与清洗。"""

    def __init__(self, lookback_days: int = 30):
        self.lookback_days = lookback_days

    def fetch_daily_kline(self, symbol: str) -> str:
        logger.info(f"[Data] 开始获取 {symbol} 的日 K 线数据...")
        try:
            df: pd.DataFrame = ak.stock_zh_a_hist(
                symbol=symbol,
                period="daily",
                adjust="qfq",
            )
        except Exception as e:
            raise TradingError(f"akshare 数据获取失败: {e}") from e

        if df is None or df.empty:
            raise TradingError(f"未获取到股票 {symbol} 的任何数据。")

        df = df.tail(self.lookback_days).copy()

        column_map = {
            "日期": "date",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "turnover",
            "涨跌幅": "pct_change",
        }
        df = df.rename(columns=column_map)
        keep_cols = [c for c in column_map.values() if c in df.columns]
        df = df[keep_cols]

        if "date" in df.columns:
            df["date"] = df["date"].astype(str)

        records = df.to_dict(orient="records")
        logger.info(f"[Data] 已清洗 {len(records)} 条记录。")
        return json.dumps(
            {"symbol": symbol, "kline": records},
            ensure_ascii=False,
        )


# ============================================================
# 模块二：策略分析大脑 (Qwen3.5 via DashScope OpenAI 兼容协议)
# ============================================================
@dataclass
class TradeDecision:
    action: str           # BUY / SELL / HOLD
    symbol: str
    target_price: float
    amount: int
    reason: str


class StrategyBrain:
    """
    通过 DashScope 的 OpenAI 兼容协议调用 Qwen 系列模型。
    DashScope endpoint: https://dashscope.aliyuncs.com/compatible-mode/v1
    """

    DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    DEFAULT_MODEL = "qwen-plus"  # 可在 .env 中改为 qwen3.5 / qwen-max 等具体型号

    SYSTEM_PROMPT = (
        "你是一名严谨的量化交易分析师。你将基于给定的最近日K线数据，"
        "对该股票进行**短线技术面**分析，并输出**严格的 JSON**交易指令。\n"
        "你必须只输出 JSON，不要包含任何额外文字、解释或 Markdown 围栏。\n"
        "JSON 字段约束：\n"
        '  - action: 字符串，仅可为 "BUY" / "SELL" / "HOLD"\n'
        "  - symbol: 字符串，股票代码\n"
        "  - target_price: 数字，建议成交价\n"
        "  - amount: 整数，交易数量(股)，HOLD 时为 0\n"
        "  - reason: 字符串，简短决策理由 (<=80字)\n"
    )

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ):
        # 兼容 DASHSCOPE_API_KEY 与 QWEN_API_KEY 两种命名
        self.api_key = (
            api_key
            or os.getenv("DASHSCOPE_API_KEY")
            or os.getenv("QWEN_API_KEY")
        )
        self.base_url = base_url or os.getenv("LLM_BASE_URL", self.DEFAULT_BASE_URL)
        self.model = model or os.getenv("LLM_MODEL", self.DEFAULT_MODEL)

        if not self.api_key:
            raise BrainDecisionError(
                "缺少 DASHSCOPE_API_KEY (或 QWEN_API_KEY) 环境变量。"
            )

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def analyze(self, market_data_json: str) -> TradeDecision:
        logger.info(f"[Brain] 调用 Qwen 进行策略分析 (model={self.model})...")
        user_prompt = (
            "以下是该股票最近的日 K 线数据 (JSON)：\n"
            f"{market_data_json}\n\n"
            "请按规范输出 JSON 交易指令。"
        )

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
                response_format={"type": "json_object"},
            )
        except Exception as e:
            raise BrainDecisionError(f"Qwen 调用失败: {e}") from e

        raw = resp.choices[0].message.content or ""
        logger.info(f"[Brain] Qwen 原始输出: {raw}")

        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as e:
            raise BrainDecisionError(f"Qwen 输出不是合法 JSON: {raw}") from e

        try:
            decision = TradeDecision(
                action=str(payload["action"]).upper(),
                symbol=str(payload["symbol"]),
                target_price=float(payload["target_price"]),
                amount=int(payload["amount"]),
                reason=str(payload.get("reason", "")),
            )
        except (KeyError, TypeError, ValueError) as e:
            raise BrainDecisionError(f"Qwen JSON 字段缺失或类型错误: {payload}") from e

        if decision.action not in {"BUY", "SELL", "HOLD"}:
            raise BrainDecisionError(f"非法 action: {decision.action}")

        logger.info(f"[Brain] 决策完成: {decision}")
        return decision


# ============================================================
# 模块四：风控与熔断机制 (Risk Management)
# ============================================================
class RiskController:
    """下单前的硬性校验。"""

    def __init__(self, max_amount: float = MAX_SINGLE_ORDER_AMOUNT):
        self.max_amount = max_amount

    def check(self, decision: TradeDecision) -> None:
        if decision.action == "HOLD":
            logger.info("[Risk] 决策为 HOLD，无需风控校验。")
            return

        notional = decision.target_price * decision.amount
        logger.info(
            f"[Risk] 单笔名义金额 = {notional:.2f} 元 (上限 {self.max_amount:.2f})"
        )

        if notional <= 0:
            raise RiskControlError(f"非法名义金额: {notional}")

        if notional > self.max_amount:
            raise RiskControlError(
                f"单笔金额 {notional:.2f} 超过硬限额 {self.max_amount:.2f}，已熔断。"
            )

        if decision.amount % 100 != 0:
            raise RiskControlError(
                f"A 股需按 100 股整手交易，当前 amount={decision.amount}。"
            )


# ============================================================
# 模块三：交易执行适配器 (OpenClaw UI Adapter)
# ============================================================
class WebPaperTradingAdapter:
    """将标准化交易指令翻译为自然语言 Prompt，通过 OpenClaw 在网页版模拟盘上完成下单。"""

    def __init__(self):
        self.account = os.getenv("BROKER_ACCOUNT")
        self.password = os.getenv("BROKER_PASSWORD")
        # 同花顺模拟炒股: https://tradesim.10jqka.com.cn/
        self.broker_url = os.getenv(
            "BROKER_URL", "https://tradesim.10jqka.com.cn/"
        )

        if not self.account or not self.password:
            raise AdapterExecutionError(
                "缺少 BROKER_ACCOUNT / BROKER_PASSWORD 环境变量。"
            )
        if openclaw is None:
            raise AdapterExecutionError(
                "未安装 openclaw SDK，无法执行 UI 自动化。"
            )

    def _build_prompt(self, decision: TradeDecision) -> str:
        verb = "买入" if decision.action == "BUY" else "卖出"
        return (
            f"请在浏览器中完成以下【同花顺模拟炒股】交易操作：\n"
            f"1. 打开网址 {self.broker_url} (同花顺模拟炒股首页)\n"
            f"2. 点击右上角「登录」，使用同花顺账号 {self.account} 登录"
            f" (密码已通过安全方式注入)\n"
            f"3. 进入「模拟交易」工作台，在左侧切换到「{verb}」标签页\n"
            f"4. 在「证券代码」输入框输入 {decision.symbol} 并等待自动匹配该标的\n"
            f"5. 在「委托价格」输入框输入 {decision.target_price:.2f}\n"
            f"6. 在「委托数量」输入框输入 {decision.amount} (单位: 股)\n"
            f"7. 点击「{verb}」提交按钮，等待弹出二次确认对话框\n"
            f"8. 等待界面校验通过后再点击「确认」完成下单\n"
        )

    def execute(self, decision: TradeDecision) -> None:
        if decision.action == "HOLD":
            logger.info("[Adapter] 决策为 HOLD，跳过下单。")
            return

        prompt = self._build_prompt(decision)
        logger.info(f"[Adapter] 下发 OpenClaw 指令:\n{prompt}")

        try:
            openclaw.execute(prompt)

            # ----------------------------------------------------------
            # TODO (VLM 二次校验):
            # 在真实生产环境中，此处应：
            #   1) openclaw.take_screenshot() 截取当前确认弹窗
            #   2) 调用视觉模型 (VLM, 例如 qwen-vl-max) 校验：
            #        - 标的代码是否与 decision.symbol 一致
            #        - 价格、数量字段是否被正确填入
            #        - 是否处于「确认下单」按钮可点击状态
            #   3) 仅在 VLM 返回 confidence > 阈值 时，才执行最终的
            #      openclaw.execute("点击确认下单按钮")
            # ----------------------------------------------------------

            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            shot_path = SCREENSHOT_DIR / f"{decision.symbol}_{decision.action}_{ts}.png"
            openclaw.take_screenshot(str(shot_path))
            logger.info(f"[Adapter] 已留存截图: {shot_path}")
        except Exception as e:
            raise AdapterExecutionError(f"OpenClaw 执行失败: {e}") from e


# ============================================================
# 主控编排
# ============================================================
class AutoTraderPipeline:
    def __init__(self, symbol: str):
        self.symbol = symbol
        self.fetcher = MarketDataFetcher(lookback_days=30)
        self.brain = StrategyBrain()
        self.risk = RiskController()
        self.adapter: Optional[WebPaperTradingAdapter] = None

    def run(self) -> None:
        logger.info(f"========== 启动自动交易流水线 symbol={self.symbol} ==========")

        market_json = self.fetcher.fetch_daily_kline(self.symbol)
        decision = self.brain.analyze(market_json)
        self.risk.check(decision)

        logger.info(
            f"[Pipeline] 最终决策: {json.dumps(asdict(decision), ensure_ascii=False)}"
        )

        if decision.action == "HOLD":
            logger.info("[Pipeline] HOLD - 本轮不执行任何下单动作。")
            return

        if self.adapter is None:
            self.adapter = WebPaperTradingAdapter()
        self.adapter.execute(decision)

        logger.info("========== 流水线执行完毕 ==========")


def main() -> int:
    symbol = sys.argv[1] if len(sys.argv) > 1 else "600519"
    try:
        AutoTraderPipeline(symbol).run()
        return 0
    except RiskControlError as e:
        logger.error(f"[Main] 风控熔断: {e}")
        return 2
    except BrainDecisionError as e:
        logger.error(f"[Main] 决策异常: {e}")
        return 3
    except AdapterExecutionError as e:
        logger.error(f"[Main] 执行异常: {e}")
        return 4
    except TradingError as e:
        logger.error(f"[Main] 业务异常: {e}")
        return 5
    except Exception as e:
        logger.exception(f"[Main] 未知异常: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
