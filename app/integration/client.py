"""
Клиент для взаимодействия с STT-сервером.
Отправляет запросы на распознавание и получает результаты.
"""

import asyncio
import aiohttp
from typing import Optional


# Таймаут для HTTP-запросов (секунды)
HTTP_TIMEOUT = 5


class PostClient:
    """
    Асинхронный post-клиент с ПЕРСЫЛЬНОЙ сессией.
    Создаёт сессию один раз и переиспользует её для всех запросов.
    """

    _shared_session: Optional[aiohttp.ClientSession] = None
    _lock: Optional[asyncio.Lock] = None

    @classmethod
    async def _get_session(cls) -> aiohttp.ClientSession:
        """Возвращает единую сессию для всех запросов."""
        if cls._shared_session is None or cls._shared_session.closed:
            if cls._lock is None:
                cls._lock = asyncio.Lock()
            async with cls._lock:
                # Double-check после получения блокировки
                if cls._shared_session is None or cls._shared_session.closed:
                    timeout = aiohttp.ClientTimeout(total=HTTP_TIMEOUT)
                    cls._shared_session = aiohttp.ClientSession(timeout=timeout)
        return cls._shared_session

    @classmethod
    async def close_session(cls):
        """Закрывает общую сессию."""
        if cls._shared_session and not cls._shared_session.closed:
            await cls._shared_session.close()
            cls._shared_session = None

    def __init__(self, url: str):
        """
        Инициализация клиента.

        :param url: URL сервера.
        """
        self.url = url

    async def post(self, text: str) -> bool:
        """
        Отправляет текстовую строку на сервер через POST-запрос.

        :param text: текст для отправки.
        :return: True, если запрос успешен.
        """
        try:
            session = await self._get_session()
            async with session.post(
                self.url,
                json={"text": text}
            ) as resp:
                return resp.status == 200
        except Exception as e:
            print(f"❌ Ошибка при отправке текста: {e}")
            return False

    async def send_json(self, data: dict) -> bool:
        """
        Отправляет JSON на сервер через POST-запрос.

        :param data: JSON данные для отправки.
        :return: True, если запрос успешен.
        """
        try:
            session = await self._get_session()
            async with session.post(
                self.url,
                json=data
            ) as resp:
                return resp.status == 200
        except Exception as e:
            print(f"❌ Ошибка при отправке данных: {e}")
            return False