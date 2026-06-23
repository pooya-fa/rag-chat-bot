"""OpenAI-compatible LLM service for grounded Persian answers."""

from __future__ import annotations

import logging
import re
from typing import Any

from app.config import DEFAULT_OPENAI_API_KEY, DEFAULT_OPENAI_BASE_URL, DEFAULT_OPENAI_MODEL

logger = logging.getLogger("chatbot.llm")

GREETING_PATTERNS = (
    r"^(hi|hello|hey)[!,.]?$",
    r"^(سلام|درود)[!,.]?$",
)


def is_greeting(message: str) -> bool:
    normalized = message.strip().lower()
    return any(re.match(pattern, normalized) for pattern in GREETING_PATTERNS)


class LLMService:
    def __init__(self) -> None:
        self._error: Exception | None = None
        self.client = None
        self.model_name = DEFAULT_OPENAI_MODEL

        if not DEFAULT_OPENAI_API_KEY:
            return

        try:
            from openai import OpenAI

            self.client = OpenAI(
                api_key=DEFAULT_OPENAI_API_KEY,
                base_url=DEFAULT_OPENAI_BASE_URL,
            )
        except Exception as exc:
            self._error = exc
            logger.warning("OpenAI client unavailable", exc_info=exc)

    def generate_answer(
        self,
        message: str,
        history: list[dict[str, Any]],
        context: list[dict[str, Any]],
    ) -> str:
        if is_greeting(message) and not context:
            return (
                "سلام! من دستیار دانش شرکت هستم. "
                "درباره فروش، پشتیبانی یا خدمات از من بپرسید."
            )

        context_snippet = "\n".join(item["text"] for item in context[:3])
        history_text = "\n".join(
            f"{entry.get('role', 'user')}: {entry.get('message', '')}"
            for entry in history[-4:]
        )

        prompt = (
            "شما یک دستیار پشتیبانی مبتنی بر بازیابی هستید. "
            "تنها از قطعات دانش ارائه‌شده از پایگاه دانش شرکت استفاده کنید. "
            "از استفاده از دانش پیش‌فرض، حدس یا ساختن اطلاعات خودداری کنید. "
            "اگر پاسخ به‌طور صریح در دانش موجود نیست، بگویید اطلاعات در پایگاه دانش موجود نیست "
            "و از کاربر بخواهید با پشتیبانی تماس بگیرد یا جزئیات بیشتری ارائه کند.\n\n"
            f"تاریخچه گفتگو:\n{history_text}\n\n"
            f"سوال کاربر: {message}\n\n"
            f"قطعات دانش:\n{context_snippet or 'هیچ قطعه دانشی یافت نشد.'}"
        )

        if self.client:
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": "فقط از دانش ارائه‌شده پاسخ دهید؛ اگر پاسخ موجود نیست اعلام کنید.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                )
                content = response.choices[0].message.content
                if content and content.strip():
                    return content.strip()
                logger.warning("OpenAI returned empty content")
            except Exception as exc:
                self._error = exc
                logger.exception("OpenAI generation failed")
                return self._fallback_response(context, generation_failed=True)

        return self._fallback_response(context, generation_failed=False)

    @staticmethod
    def _fallback_response(context: list[dict[str, Any]], *, generation_failed: bool) -> str:
        if generation_failed:
            if context:
                return (
                    "اطلاعات مرتبطی در پایگاه دانش پیدا شد، اما تولید پاسخ با خطا مواجه شد. "
                    "لطفاً دوباره تلاش کنید."
                )
            return "در حال حاضر قادر به پاسخگویی نیستم. لطفاً بعداً تلاش کنید."

        if context:
            return (
                "اطلاعات مرتبطی در پایگاه دانش پیدا شد. "
                "لطفاً سوال دقیق‌تری بپرسید تا بتوانم پاسخ دهم."
            )
        return "اطلاعات کافی در پایگاه دانش برای پاسخ به این سوال وجود ندارد."
